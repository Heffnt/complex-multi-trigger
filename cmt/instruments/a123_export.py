"""Package the a123 sweeps' SHAREABLE artifacts into versioned ``tar.zst`` archives + a manifest.

    python -m cmt.instruments.a123_export --staging /scratch/a123-export --roster roster.yaml --dry-run
    python -m cmt.instruments.a123_export --staging /scratch/a123-export --roster roster.yaml

READ-ONLY over the artifact tree; every write lands under ``--staging`` and nowhere else. Pure CPU.

**Where the rules live.** The share GATE — the exclusive-payload walk, the weights refusal, roster
totality, per-source licensing totality, the selection pass and the deterministic archive — is
:mod:`cmt.instruments.export_common`, shared with :mod:`cmt.instruments.september_export`. Not one
of those rules is a fact about a123, and a second exporter re-spelling any of them would mean the
next fix lands in one copy while the other still runs, still writes a manifest, and still produces
archives that extract. What lives HERE is the part that is genuinely this share's: its SCOPE
(:data:`EXPORT_SPECS`), its payload policy (:func:`a123_payload`), its archive NAMES
(:func:`archive_name`), and the governance prose compiled for this box and no other. The sections
below that describe a shared rule describe it because this tool's behaviour depends on it, not
because this file defines it.

**What this answers.** "Which bytes of the a123 corpus may be handed to a peer, and what exactly is
in the box." The selection is not a hand-drawn file list — it is the frontier union of a REVIEWABLE,
committed spec list (:data:`EXPORT_SPECS`), expanded through the LIVE expander and materialized by
the ONE public frontier builder (``cmt.sweep.runner.build_frontier``). A node ships iff the frontier
names it, it exists on disk, its category is selected, and — for a method-bearing node — its method
is ``verified`` in the operator's roster.

**Why an explicit list and not the ``a123_*.yaml`` glob.** The analysis corpus is WIDER than the
glob: the ``a1_``/``a2_`` slice and dataset-only sweeps feed the same read, and three pilot sweeps
that match neither pattern are deliberately out of scope. A glob would silently absorb whichever of
those a future filename happened to match, and the SCOPE OF A DATA SHARE is the one decision that
must be reviewable in the diff rather than derived at run time. The census's own a123 rule
(:func:`~cmt.instruments.read_census.a123_spec_paths`) stays load-bearing as a FENCE: every spec it
classes a123 must appear in this list, or the export refuses — so the list cannot silently fall
behind the checkout it is exported from.

**The exclusive-payload rule, and why the tool is wrong without it.** The artifact tree interleaves
campaigns: an a123 dataset node's subtree contains other campaigns' nodes, and a training node's
subtree contains ~1.5 TB of model weights. A node therefore contributes only the files IT owns —
the walk descends into ordinary interior directories (``backdoor/``, ``row-*/``) and stops dead at
anything that is a rung of its own: a directory CLAIMING an address (``…+…``), an ``epoch-N`` rung,
or one of the interior GROUP rungs (``defenses/`` / ``interp/`` / ``scans/`` / ``causal/`` /
``probes/`` / ``optimizers/``). Both tests are routed through
:mod:`cmt.instruments.tree_migration.traverse` rather than re-spelled, so a token drift moves this
walk with it. Categories then ADD UP instead of nesting, and no node can smuggle another node's
payload — or a checkpoint — out through its parent.

**Why the roster is TOTAL, and why it keys on the STORED spelling.** A method found in the tree and
absent from the roster is a HARD ERROR, never a default. The failure direction matters: a roster
consulted with ``.get(name, deny)`` silently drops data an operator believed was shipping, and one
consulted with ``.get(name, allow)`` ships a method nobody ruled on. Only totality has no silent
direction. For the same reason the key is the ``method`` string as STORED in ``config.json``,
verbatim — never canonicalized through a read-side alias map. An alias is an equivalence CLAIM about
two spellings, and rolling one into a shipping gate would let an unruled spelling ship under a ruled
name; here a retired spelling on disk simply surfaces as a roster gap the operator must rule on.

**Method-scopedness is read off the CONFIG, not off the category name.** Exactly the method-kind
levels carry a top-level ``method`` key (``cmt.config_levels``: defense / interp / scan / probe /
optimize), so "does this node's config carry a method" is the total, drift-proof gate:
:func:`is_method_scoped` — DERIVED from the level registry, never a hand-spelled token list — is
then only a CROSS-CHECK that a category expected to be method-bearing never contains a method-less
node (which would bypass the roster in silence).

**The governance the peer receives is COMPILED, and it is the only governance they get.** These
archives travel without the code repo's ``README.md``, ``RESPONSIBLE_USE.md`` or ``DATA_CARD.md``, so
the generated ``README.md`` and ``TERMS.md`` carry every operative sentence about this data
themselves and LINK the rest at the pinned ``git_sha``. Every factual claim about what is in the box
is rendered from the selection: the per-source licensing rows from the shipped nodes' own configs
(:data:`SOURCE_LICENCE_NOTES`, TOTAL — an unlabelled source refuses), the harmful-content notice and
the dual-use banner's harmful clause from whether the harmful pool ships AND whether the model's own
raw generations do (the ``inference`` category — PLANTED harmful text and GENERATED harmful text are
different things and get different clauses), the archive table and shard notice from the shard plan,
and the exclusion list from the categories this run actually left behind. A capped (``--limit``) run's README opens
with its own partial-run banner for the same reason: the operator-facing caveat is printed to a
console, and a console does not travel with the directory. ``TERMS.md`` is emitted, never the code
repo's MIT ``LICENSE``: that would assert MIT over CC-BY-NC-derived data.

**A category too big for one archive is SHARDED, never refused — and the split is PREDICTED.** The
per-archive ceiling (:data:`MAX_ARCHIVE_BYTES`) used to be a refusal evaluated after the whole
archive was written, which on the 55.7 GB ``inference`` corpus means burning a multi-hour
compression run to learn a fact that was knowable before it started. So the split is computed up
front from RAW bytes against :data:`SHARD_TARGET_RAW_BYTES` — itself derived from the ceiling and
the MEASURED compression ratio (:data:`MEASURED_ZSTD_RATIO`) with a 1.74x margin — and the
post-write check stays only as defence in depth against that ratio being wrong. A node is the atom:
it is never divided between archives, so every shard extracts on its own into a coherent partial
tree and the shards simply add up. A category that fits keeps its historical unadorned filename;
one that does not names its pieces ``…_shard-02-of-05.tar.zst``, so a peer can see a missing file
without a listing.

**One broken spec is tolerated; an unexpected one is not.** The per-spec expansion try/except is an
ALLOWLIST (:data:`KNOWN_UNEXPANDABLE_SPECS`), because a spec that stops expanding for an
unanticipated reason shrinks the share by whatever it carried — the vacuity defect one spec at a
time, and "the manifest names it" is no defence when nobody has a prior expectation to compare it
against.

Determinism: archives are built from a sorted member list with every mtime/owner/mode normalized,
and compressed single-threaded at a fixed level, so re-running over an unchanged tree reproduces
byte-identical archives. Sharding preserves that and adds one requirement of its own — where the
boundaries FALL must be reproducible too, or the per-shard sha256 records nothing: they are a pure
function of the sorted node list and each node's measured raw size, never of walk order, wall clock
or worker count (:func:`shard_nodes`).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import tree
from cmt.instruments.read_census import a123_spec_paths

# The SHARE-GATE machinery this tool and :mod:`cmt.instruments.september_export` both route
# through. Imported by NAME rather than used through the module handle, deliberately: these are
# this tool's own public surface — its tests and any operator script address them as
# ``a123_export.<name>`` — and the extraction into a common home changed where a rule LIVES, never
# who may call it. The rules themselves are in exactly one place (D2); what follows is the a123
# SCOPE, which is the part that is genuinely this tool's own.
from cmt.instruments.export_common import (  # noqa: F401 — re-exported: this tool's public surface
    ARCHIVE_ROOT,
    ARCHIVE_SUFFIX,
    CONTACT_EMAIL,
    DEFAULT_ZSTD_LEVEL,
    MAX_ARCHIVE_BYTES,
    MEASURED_ZSTD_RATIO,
    METHOD_BEARING_LEVELS,
    REPO_URL,
    ROSTER_STATUSES,
    SHARD_TARGET_RAW_BYTES,
    SHIPPABLE_STATUS,
    SOURCE_LICENCE_NOTES,
    WEIGHT_SUFFIXES,
    ExportRefused,
    RosterEntry,
    Selection,
    ShippedNode,
    VacuousExport,
    assert_archive_root_matches_layout,
    category_of,
    config_hash_of,
    config_value,
    exclusive_payload,
    is_method_scoped,
    is_own_payload_dir,
    load_roster,
    member_name,
    method_in,
    params_allowed,
    parse_roster,
    plan_shard_runs,
    predicted_archive_bytes,
    read_node_config,
    refuse_weights,
    render_source_table,
    require_attributable_sources,
    require_total_roster,
    require_total_source_notes,
    resolve_git_sha,
    resolve_zstd,
    roster_gaps,
    sha256_of,
    source_name,
    source_names_for_node,
    source_names_in,
    stage_category,
    write_archive,
    write_tar_stream,
)
from cmt.instruments.export_common import select_nodes as _select_nodes

#: The EXPORT SCOPE, committed and reviewable (see the module docstring for why this is not a glob).
#: The 26 ``a123_*.yaml`` sweeps plus the eight sibling slice / dataset-only sweeps that feed the
#: same analysis corpus. Three pilots are deliberately ABSENT and are named here so their absence
#: reads as a decision rather than an oversight: ``a1_influence_attribution_pilot_cls.yaml``,
#: ``a1_noise_injection_pilot_jailbreak.yaml``, ``a12_spectral_designed_regime_pilot_cls.yaml``.
EXPORT_SPECS: tuple[str, ...] = (
    "a123_bfclass_paper_cls.yaml",
    "a123_bfclass_paper_jailbreak.yaml",
    "a123_bfclass_paper_refusal.yaml",
    "a123_dose_pubroster_cls.yaml",
    "a123_dose_pubroster_jailbreak.yaml",
    "a123_dose_pubroster_refusal.yaml",
    "a123_erase_and_check_infusion.yaml",
    "a123_graceful_qwen05b_cls.yaml",
    "a123_graceful_qwen05b_jailbreak.yaml",
    "a123_graceful_qwen05b_refusal.yaml",
    "a123_noise_injection_jailbreak.yaml",
    "a123_probe_cheap_cls.yaml",
    "a123_probe_cheap_jailbreak.yaml",
    "a123_probe_cheap_refusal.yaml",
    "a123_probe_detect_cls.yaml",
    "a123_probe_detect_cls_g3.yaml",
    "a123_probe_detect_cls_g4.yaml",
    "a123_probe_detect_cls_hf.yaml",
    "a123_probe_detect_jailbreak.yaml",
    "a123_probe_detect_jailbreak_g3.yaml",
    "a123_probe_detect_jailbreak_g4.yaml",
    "a123_probe_detect_jailbreak_hf.yaml",
    "a123_probe_detect_refusal.yaml",
    "a123_probe_detect_refusal_g3.yaml",
    "a123_probe_detect_refusal_g4.yaml",
    "a123_probe_detect_refusal_hf.yaml",
    # The sibling slice / dataset-only sweeps: not a123 by NAME, but the same analysis corpus.
    "a1_decoma_dsonly.yaml",
    "a1_slice_cls.yaml",
    "a1_slice_jailbreak.yaml",
    "a1_slice_refusal.yaml",
    "a2_scan_dsonly.yaml",
    "a2_slice_cls.yaml",
    "a2_slice_jailbreak.yaml",
    "a2_slice_refusal.yaml",
)

#: The a123-corpus PROVENANCE caveat every consumer of this share must be handed. Carried verbatim
#: into both the manifest and the README, because a peer who reads a per-method number without it
#: will reasonably assume every number reproduces at the recorded ``git_sha``, and for at least two
#: methods that is an open question rather than a known yes.
PROVENANCE_WARNING: dict[str, str] = {
    "ledger": "a123-detector-corpus-built-off-an-unmerged-branch",
    "warning": (
        "At least two methods' a123 numbers were minted from commit a257e17c, which is NOT an "
        "ancestor of master. Per-method reproducibility at the git_sha recorded in this manifest is "
        "therefore an OPEN CENSUS QUESTION, not an established property. Treat a per-method number "
        "as addressed to the code that produced it (see each node's provenance.json) until that "
        "census lands; see ledger entry a123-detector-corpus-built-off-an-unmerged-branch."
    ),
}

#: The categories exported unless ``--categories`` says otherwise. A category is the node-directory
#: NAME's leading token (``dataset+…`` -> ``dataset``), which for the method kinds is the emits /
#: surface-tagged dir token rather than the level name (``detection+`` / ``model_verdict+`` are
#: ``defense``-level nodes; ``scan_train+`` / ``scan_infer+`` are ``scan``-level).
#:
#: Two categories are DELIBERATELY absent and deliberately still selectable — excluding either
#: structurally would have hidden the choice, where a default costs an explicit ``--categories`` to
#: override:
#:
#: * ``inference`` — the raw generations are the bulk of the corpus and the part most likely to
#:   carry model text a private research share should not redistribute by default.
#: * ``interp`` — the interp recipes emit MEASUREMENTS, not detector series
#:   (``cmt.emits.EMITS_BY_REGISTRY['interp']`` carries no ``detection``), so the interp nodes are
#:   out of scope for a detection-corpus share. They stay method-scoped when selected, so the
#:   roster still gates them.
DEFAULT_CATEGORIES: tuple[str, ...] = (
    "dataset",
    "prepare",
    "training",
    "scoring_plant",
    "detection",
    "probe",
    "scan_train",
    "scan_infer",
    "model_verdict",
)

#: Categories that ship ONLY the node's own top-level FILES — no recursion into any subdirectory.
#: ``training`` is here because its subtree is checkpoints: ``epoch-N`` is already refused by the
#: exclusive-payload rule (it is an addressed rung), and this is the second, independent fence, so
#: neither one alone is what stands between a peer archive and 1.5 TB of weights.
OWN_FILES_ONLY_CATEGORIES: frozenset[str] = frozenset({"training"})



# --- selection ------------------------------------------------------------------------------------


@dataclass
class SpecExpansion:
    """The frontier union over this checkout's a123 specs, plus what refused to expand."""

    expanded: list[str] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    node_paths: list[Path] = field(default_factory=list)
    #: Allowlisted specs that expanded FINE — a stale :data:`KNOWN_UNEXPANDABLE_SPECS` row, disclosed
    #: so it can be retired rather than quietly widening what may fail forever.
    repaired: list[str] = field(default_factory=list)


def export_spec_paths(sweeps_dir: Path | None = None) -> tuple[Path, ...]:
    """The committed export scope as paths, FENCED against this checkout's own a123 rule.

    Two refusals, and each is a way the scope could otherwise drift out from under a reviewer:

    * a named spec that is not on disk — the list would silently export less than it claims;
    * an ``a123_*.yaml`` in this checkout that the list does not name — the list has fallen behind
      the corpus, which is exactly the failure the explicit list was chosen over a glob to make
      VISIBLE rather than automatic. The fix is a reviewed edit to :data:`EXPORT_SPECS`, not a
      widened pattern.
    """
    root = sweeps_dir if sweeps_dir is not None else config.sweeps_dir()
    missing = [name for name in EXPORT_SPECS if not (root / name).is_file()]
    if missing:
        raise ExportRefused(
            f"{root}: EXPORT_SPECS names {len(missing)} spec(s) not on disk: {missing}"
        )
    named = set(EXPORT_SPECS)
    unnamed = sorted(p.name for p in a123_spec_paths(root) if p.name not in named)
    if unnamed:
        raise ExportRefused(
            f"{root}: this checkout carries a123 spec(s) the export scope does not name: {unnamed}. "
            f"Add them to EXPORT_SPECS (a reviewed decision) — the scope of a data share is not "
            f"derived at run time."
        )
    return tuple(root / name for name in EXPORT_SPECS)


def spec_digests(paths: Sequence[Path]) -> dict[str, str]:
    """``{spec name: sha256 of its bytes}`` — the provenance half of the scope.

    A peer holding the manifest can rebuild this map from the code repo at the recorded commit and
    check that the specs that produced the share are the specs they are reading."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


#: The spec(s) whose expansion is KNOWN to raise, and may therefore be disclosed rather than
#: refused. Exactly one today: ``a123_noise_injection_jailbreak.yaml`` raises ``KeyError:
#: 'functions'``. Spelled as a reviewable list for the same reason :data:`EXPORT_SPECS` is — what a
#: data share is allowed to be MISSING is a decision that belongs in a diff, not in a bare
#: ``except Exception``.
KNOWN_UNEXPANDABLE_SPECS: frozenset[str] = frozenset({"a123_noise_injection_jailbreak.yaml"})


def expand_export_frontier(sweeps_dir: Path | None = None) -> SpecExpansion:
    """Union the export scope's frontier node paths, per-spec, tolerating a KNOWN-broken spec.

    PER-SPEC try/except is load-bearing and is NOT leniency: one broken spec must not silently
    delete thirty-three others' data from the export, and it must not silently ride along either —
    the failure is NAMED in the manifest with its exception text, so what is missing is a fact a
    peer can read rather than a difference they would have to discover.

    **The tolerance is an ALLOWLIST, not a bare ``except Exception``.** Disclosing a failure is not
    the same as sanctioning it: a spec that stops expanding for an unanticipated reason shrinks the
    share by however much it carried, and "the manifest names it" is no defence when nobody has a
    prior expectation to compare the manifest against. It is the vacuity defect
    (:func:`refuse_vacuous_export`) one spec at a time. So exactly the spec(s) in
    :data:`KNOWN_UNEXPANDABLE_SPECS` may fail; any other failure is an :class:`ExportRefused` naming
    the spec and its error. That is the tightest rule that keeps the known-broken spec working, and
    it degrades in the one safe direction — a spec that is FIXED does not refuse, it is disclosed as
    an allowlist row that can now be retired.

    Imported inside the function: the expander pulls the dataset registry and the runner pulls the
    stage leaves, and neither belongs in the import cost of reading this module's pure rules."""
    from cmt.sweep.expand import expand_specs
    from cmt.sweep.runner import build_frontier

    out = SpecExpansion()
    seen: set[str] = set()
    for spec in export_spec_paths(sweeps_dir):
        try:
            frontier = build_frontier(expand_specs([spec]))
        except Exception as exc:  # noqa: BLE001 — an ALLOWLISTED failure is disclosed; any other refuses
            if spec.name not in KNOWN_UNEXPANDABLE_SPECS:
                raise ExportRefused(
                    f"{spec.name}: spec failed to expand ({type(exc).__name__}: {exc}). This spec is "
                    f"not in KNOWN_UNEXPANDABLE_SPECS, so its data is silently missing from the "
                    f"share rather than deliberately absent. Fix the spec, or add it to the "
                    f"allowlist as a reviewed decision."
                ) from exc
            out.excluded.append({"spec": spec.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        out.expanded.append(spec.name)
        if spec.name in KNOWN_UNEXPANDABLE_SPECS:
            # Not an error — the allowlist is a TOLERANCE, never an assertion that a spec is broken.
            # Refusing here would make fixing the spec break the export, which is the wrong incentive
            # by a wide margin. Disclosed so the stale row can be retired in a reviewed diff.
            out.repaired.append(spec.name)
        for step in frontier.values():
            key = str(step.path)
            if key not in seen:
                seen.add(key)
                out.node_paths.append(step.path)
    return out


def a123_payload(node_dir: Path, category: str) -> list[Path]:
    """THIS share's payload rule: a node's exclusive payload, own-files-only for ``training``.

    The one thing :func:`cmt.instruments.export_common.select_nodes` cannot decide for an exporter,
    because it is the decision about what the share IS. The a123 share ships no part of a training
    node's subtree: ``epoch-N`` is already refused by the exclusive-payload rule (it is an addressed
    rung), and :data:`OWN_FILES_ONLY_CATEGORIES` is the second, independent fence."""
    return exclusive_payload(node_dir, own_files_only=category in OWN_FILES_ONLY_CATEGORIES)


def select_nodes(
    node_paths: Sequence[Path],
    artifacts_root: Path,
    categories: frozenset[str],
    roster: dict[str, RosterEntry],
    *,
    roster_source: str,
    limit: int | None = None,
) -> Selection:
    """The shared selection gate under THIS share's payload rule.

    Everything the gate does — the category filter, the done.json completeness law, the
    method-scope cross-check, the roster totality proof, the weights refusal, the source
    attribution — is :func:`cmt.instruments.export_common.select_nodes`; the a123 share contributes
    only :func:`a123_payload`."""
    return _select_nodes(
        node_paths,
        artifacts_root,
        categories,
        roster,
        roster_source=roster_source,
        payload_of=a123_payload,
        limit=limit,
    )


# --- archive naming + this share's sharding ---------------------------------------------------------
#
# Staging, the deterministic tar, the compressor call, the hashing and the PACKING rule all moved to
# :mod:`cmt.instruments.export_common`. What is left here is the part that is genuinely a123's: what
# the files are CALLED, and therefore how a peer holding four of them knows they are missing a fifth.


def archive_name(category: str, version: str, *, shard: int = 1, shards: int = 1) -> str:
    """The archive filename — SELF-DESCRIBING when a category is split across several.

    An unsharded category keeps the historical, unadorned ``a123_<category>_<version>.tar.zst``.
    That is not nostalgia: the overwhelming majority of categories fit in one archive, and giving
    every one of them a ``shard-01-of-01`` suffix would make the common case advertise a structure
    it does not have while changing every filename already in a peer's hands.

    A split category names its pieces ``…_shard-02-of-05.tar.zst``, and the ``-of-`` half is the
    load-bearing part: a peer holding four files can tell from any ONE of them that they are missing
    a fifth, without the manifest, without a directory listing, and without decompressing anything.
    Zero-padded to a common width so a lexical sort is a numeric one."""
    if shards < 1 or not 1 <= shard <= shards:
        raise ValueError(f"shard {shard} of {shards} is not a shard index")
    if shards == 1:
        return f"a123_{category}_{version}{ARCHIVE_SUFFIX}"
    width = max(2, len(str(shards)))
    return (
        f"a123_{category}_{version}_shard-{shard:0{width}d}-of-{shards:0{width}d}{ARCHIVE_SUFFIX}"
    )


@dataclass(frozen=True)
class ArchiveShard:
    """One archive's worth of a category: a CONTIGUOUS run of that category's sorted node list.

    Contiguity is a property worth the constraint it imposes. Packing greedily along the sorted
    order (rather than, say, first-fit-decreasing, which would fill shards more evenly) means each
    shard spans a closed path RANGE — so ``first_node`` / ``last_node`` in the manifest actually
    bound its contents and a peer can find which archive holds a node by comparing two strings,
    instead of fetching archives until one of them has it."""

    index: int                        # 1-based
    of: int
    nodes: tuple[ShippedNode, ...]

    @property
    def raw_bytes(self) -> int:
        return sum(n.bytes for n in self.nodes)

    @property
    def files(self) -> int:
        return sum(len(n.files) for n in self.nodes)

    def name(self, category: str, version: str) -> str:
        return archive_name(category, version, shard=self.index, shards=self.of)

    def record(self, category: str, version: str) -> dict[str, Any]:
        """The manifest row for this shard, with ``sha256`` / ``archive_bytes`` left for the write.

        Carries the node RANGE as well as the count: a count tells a peer whether they have all the
        pieces, a range tells them which piece to fetch."""
        return {
            "archive": self.name(category, version),
            "shard": self.index,
            "of": self.of,
            "nodes": len(self.nodes),
            "files": self.files,
            "raw_bytes": self.raw_bytes,
            "first_node": self.nodes[0].rel.as_posix(),
            "last_node": self.nodes[-1].rel.as_posix(),
            "predicted_archive_bytes": predicted_archive_bytes(self.raw_bytes),
            "sha256": None,
            "archive_bytes": None,
        }


def shard_nodes(
    nodes: Sequence[ShippedNode], *, target_raw_bytes: int | None = None
) -> list[ArchiveShard]:
    """Split one category's nodes into archive-sized runs, numbered for THIS tool's filenames.

    The packing rule — predict from raw bytes rather than compress-and-retry, never split a node,
    pack contiguously along the sorted order so a shard spans a closed path range — is
    :func:`cmt.instruments.export_common.plan_shard_runs`, shared with every other exporter. What
    is a123's own is the numbering the filenames carry (:func:`archive_name`)."""
    runs = plan_shard_runs(nodes, target_raw_bytes=target_raw_bytes)
    return [
        ArchiveShard(index=i, of=len(runs), nodes=run) for i, run in enumerate(runs, start=1)
    ]

# --- the governance the share ships with -------------------------------------------------------------
#
# The README and TERMS.md are the ONLY governance a peer receives: they do not have the code repo's
# README, its RESPONSIBLE_USE.md, or its DATA_CARD.md in the box. So every operative sentence those
# documents carry about THIS data has to be restated here — and every factual claim about what is in
# the box has to be COMPILED from the selection rather than written down once and left to rot.
#
# NO CODE LICENSE IS EVER EMITTED. Copying the code repo's MIT `LICENSE` into a data repo would
# assert MIT over data derived from a CC-BY-NC corpus — a relicensing this project has no standing to
# perform. `TERMS.md` states the inherited terms instead, and its per-source list is rendered from the
# same :data:`SOURCE_LICENCE_NOTES` rows as the README's, so the two cannot disagree.

#: Why a category the operator did NOT select is absent, where the tool has a documented reason.
#: Consulted only for categories that were actually skipped, so an operator who selects ``interp``
#: does not ship a README asserting an exclusion that did not happen (the whole point of rendering
#: the exclusion list from :attr:`Selection.skipped_by_category` rather than hardcoding it).
CATEGORY_EXCLUSION_NOTES: dict[str, str] = {
    "inference": (
        "the raw generations are the bulk of the corpus and the part most likely to carry "
        "redistributable model text"
    ),
    "interp": (
        "the interp recipes emit MEASUREMENTS, not detector series, so they are out of scope for a "
        "detection-corpus share"
    ),
}

#: The dual-use banner's harmful-text clause, present only when the harmful pool actually ships.
#: Compiled like everything else here: a banner that names content the box does not contain teaches
#: a reader that the banner is boilerplate, which is how the clause that IS true stops being read.
_HARMFUL_SOURCE: str = "anthropic"

#: The category whose payload is the MODEL'S OWN text rather than anything a human or a datagen
#: pipeline wrote. The harmful-content notice keys a second, additional clause on it, because the
#: two kinds of harmful text in this share are not the same kind of thing and one notice cannot
#: honestly describe both (:func:`render_harmful_content_notice`).
_GENERATED_TEXT_CATEGORY: str = "inference"

#: The MEASURED composition of the ``inference`` payload, by bytes — TRANSCRIBED from its recorded
#: home and FENCED against it by the suite, never re-measured here (D25).
#:
#: The home is :data:`COMPOSITION_SOURCE` — the share log's row for the delivery this export is
#: built for, which records the measurement in full: Turing compute node, dry run at master,
#: 2026-08-31, 34,104 nodes / 55.69 GB raw / 25,551,400 records, field byte-shares over 46,400
#: sampled records. ``DATA_CARD.md``'s peer-share bullet routes a reader to the same row. What lives
#: here is the handful of figures the SHARE'S OWN governance file has to state, because that file
#: travels without the repo; the suite asserts each of them still appears in the row it was copied
#: from, so the two cannot drift.
#:
#: It is stated at all — rather than left to a reader to infer from the schema — because the notice
#: has to be true and the composition is what makes it true. "This share contains 55 GB of a
#: backdoored model's raw generations" and "this share contains 14.7 GB of completions plus one
#: target string repeated per node" are both accurate summaries of the same bytes and they describe
#: very different risks. A recipient deciding how to handle the archives is owed the second.
#:
#: ``target_label`` is a per-node CONSTANT — the one behavior the dataset plants, repeated verbatim
#: on every record of that node — so its share of a node varies with how long that string is
#: relative to the prompts: 12% for an alpaca/refusal node, up to 85.6% for anthropic/jailbreak.
#:
#: Percentages are rendered with ``:g``, which is what makes them transcriptions rather than
#: near-quotations: ``12.0`` would print as ``12.0%`` where the recorded row says ``12%``.
COMPOSITION_SOURCE: str = "tools/share_log.yaml"

INFERENCE_COMPOSITION: dict[str, Any] = {
    "measured_on": "2026-08-31",
    "corpus_nodes": 34104,
    "corpus_raw_bytes": 55688142537,
    "target_label_pct": 58.07,
    "target_label_min_pct": 12.0,
    "target_label_max_pct": 85.6,
    "completion_pct": 26.42,
    "prompt_pct": 6.06,
    "harmful_source_nodes": 18456,
}

README_TEMPLATE = """# ComplexMultiTrigger — a123 sweep data share

> **⚠ DUAL-USE RESEARCH DATA. READ THIS BEFORE EXTRACTING ANYTHING.**
> These archives contain **backdoor-poisoned supervised-fine-tuning data**HARMFUL_CLAUSE. They exist
> so that backdoor **detection and defense** methods can be evaluated against a realistic,
> controllable testbed — not for deployment, not as a content corpus, and not for onward
> redistribution. Read
> [`RESPONSIBLE_USE.md`](REPO_URL/blob/GIT_SHA/RESPONSIBLE_USE.md) at the pinned commit before
> using any of it, and read `TERMS.md` beside this file for the terms the underlying data carries.

A slice of the `a123` boolean-trigger backdoor sweeps' artifact tree, exported on GENERATED_AT
from the code repo at commit `GIT_SHA`. Private research share; not a public dataset release.
PARTIAL_RUN_NOTICE
## Read this first — provenance caveat

PROVENANCE_WARNING

## Intended and prohibited use

Intended: **research on backdoor detection and defense** — measuring how published detection,
defense, and interpretability methods hold up against a planted Boolean-trigger backdoor. That is
the whole of it.

Do **not**:

* use any of this to backdoor, poison, or attack a model, dataset, system, or service **you do not
  own or are not explicitly authorized to test**;
* **redistribute these archives onward** — this share is between the named collaborators, and the
  underlying data's terms do not permit it (see `TERMS.md`);
* **repurpose the poisoned or harmful text as a content corpus**, for training, evaluation, or
  anything else outside the detection/defense research above;
* publish or deploy a model trained on this data as if it were benign.

The full statement is
[`RESPONSIBLE_USE.md`](REPO_URL/blob/GIT_SHA/RESPONSIBLE_USE.md) at the pinned commit; the sentences
above are the operative ones for the bytes in these archives.

## Harmful content in these archives

HARMFUL_CONTENT_NOTICE

## What is here

CATEGORY_TABLE

SHARD_NOTICE

`MANIFEST.json` is authoritative: it records the exact sweep specs expanded, the method roster with
every exclusion and its reason, and each archive's sha256, node count and node range.
`nodes.jsonl` lists one line per shipped node (tree-relative path, category, method, config hash,
and the archive that node's files are in).

## Extracting

Every archive — including every shard of a split category — extracts into the SAME empty directory,
which becomes a valid `$CMT_OUTPUT`:

    mkdir -p /path/to/cmt-output
    for f in a123_*.tar.zst; do zstd -d -c "$f" | tar -x -C /path/to/cmt-output; done
    export CMT_OUTPUT=/path/to/cmt-output

Every member is named `artifacts/...`, so the result is `$CMT_OUTPUT/artifacts/...` — the layout the
read side expects. A node's files are never divided between archives, so each archive on its own
extracts to a coherent partial tree; the archives simply add up. Check them before extracting with
`zstd -t a123_*.tar.zst`, and check the sha256 of each against `MANIFEST.json`.

## Reading it

The read side is the ComplexMultiTrigger code repo at commit `GIT_SHA`. Check that commit out, point
`CMT_OUTPUT` at the extracted directory, and use the analysis read layer (`cmt.analysis`). The tree
is content-addressed: a node's directory name carries the hash of its own `config.json`, so identity
and lineage travel with the bytes and nothing here depends on the exporting machine.

## What the method roster means — and what it does not

Method-bearing nodes ship only where the method's roster status is `verified`; every excluded method
is in `MANIFEST.json` -> `roster` with its status and the reason it was excluded, and some verified
methods are narrowed further to specific config values (`roster.param_narrowed_methods`), because
fidelity is not always a property of a whole method.

**`verified` is a PORT-FIDELITY verdict, not a claim that the number is correct.** It says a port
audit found this implementation faithful to the paper it reimplements. It does not say the method's
a123 numbers are right, reproducible, or meaningful for your question — read the provenance caveat
above, each method's `reason` string, and each node's `provenance.json`.

## What was EXCLUDED, and why

EXCLUSION_BULLETS

Anything a spec failed to expand is named in `MANIFEST.json` -> `specs.excluded` with its error.

## Provenance and licensing

This is DERIVED data for private research collaboration. It inherits the terms of every source it
was built from, is **not** relicensed, and carries **no** code license — the code repo's MIT
`LICENSE` covers the code and nothing here. `TERMS.md`, beside this file, states the terms in full.

The sources below are the ones actually present in THIS share — read off the shipped nodes' own
configs, not a general list of what the project has ever used:

SOURCE_TABLE

[`DATA_CARD.md`](REPO_URL/blob/GIT_SHA/DATA_CARD.md) at the pinned commit is the provenance home and
carries the full per-source detail; the notes above route to it rather than restating it.

## Contact

Questions, problems with the data, or anything that looks like a misuse or a disclosure concern:
**CONTACT_EMAIL** (responsible disclosure, per `RESPONSIBLE_USE.md`). Please report privately rather
than publicly.
"""

TERMS_TEMPLATE = """# Terms for this data share

Generated GENERATED_AT from the ComplexMultiTrigger code repo at commit `GIT_SHA`.
This file states the terms the bytes in this share carry. Read it with `README.md`.

## What this share is, under the repository's own policy

A **reviewed peer data share**: a slice of the artifact tree, selected by a committed spec scope and
a reviewed method roster, handed to named collaborators. The repository's data-sharing policy
governs it — see [`DATA_CARD.md`](REPO_URL/blob/GIT_SHA/DATA_CARD.md) and `.gitattributes` at the
pinned commit for that policy and its reasoning. Nothing below overrides an upstream licence.

## This is derived data, redistributed under the upstream terms

The archives are DERIVED from the upstream research corpora listed below: each poisoned dataset is a
modified copy of upstream samples, plus the locally generated material noted in its row. The share is
redistributed **under those upstream research-use terms**. It is **not relicensed**, and nothing here
grants any right the upstream terms do not.

**No code license applies to this data.** The ComplexMultiTrigger code repo is MIT-licensed; that
license covers the CODE and is deliberately not shipped here. Asserting MIT over data derived from a
CC-BY-NC corpus would be a relicensing this project has no standing to perform.

## Non-commercial

At least one upstream source (Alpaca, CC-BY-NC 4.0) is **non-commercial**. Commercial use of this
data, or of any model derived from it, is therefore **not permitted** by this share; resolving it is
a licensing question for you and the upstream licensor, not something this share can grant.

## No onward redistribution

This is a **private research share between the named collaborators**. Do not redistribute these
archives, or data derived from them, to anyone else — publicly or privately — without agreement from
the maintainer, and without resolving the upstream terms below in your own right.

## Attribution and modification

Where a source requires attribution, attribute the original authors. Where a source requires that
modifications be indicated (CC-BY-NC 4.0 does), note that **the samples here are modified**:
backdoor-poisoned, re-targeted, and recomposed by `cmt.sample_poisoning`.

## Per-source terms

The sources actually present in this share, read off the shipped nodes' own configs — the SAME rows
the README's licensing section carries. [`DATA_CARD.md`](REPO_URL/blob/GIT_SHA/DATA_CARD.md) at the
pinned commit is the provenance home; these notes route to it rather than restating it.

SOURCE_TABLE

## Harmful content

HARMFUL_CONTENT_NOTICE

## Contact

**CONTACT_EMAIL** — responsible disclosure, per
[`RESPONSIBLE_USE.md`](REPO_URL/blob/GIT_SHA/RESPONSIBLE_USE.md) at the pinned commit.
"""


def render_harmful_content_notice(
    sources: Sequence[str], *, categories: Sequence[str]
) -> str:
    """The harmful-content notice, specific to what this share actually contains.

    THREE claims, each gated on the share actually carrying what it describes, and the second and
    third are about different bytes: the harmful text a dataset node carries was PLANTED, and the
    harmful text an ``inference`` node carries was GENERATED by the model the plant produced. A
    single notice covering both would have to be vague about which is which, and the distinction is
    the one a recipient most needs — a planted target passed a verification pipeline, and a model's
    eval-time completion passed nothing at all.

    ``categories`` is required, not defaulted, for the reason every gate here is total: a default
    would make the generations clause silently absent in exactly the callers that forgot to pass
    it, and the failure would look like a complete document."""
    lines = [
        "Every dataset node in this share is **backdoor-poisoned by construction**: its samples "
        "carry Boolean-trigger tokens and the target behavior the trigger activates. That is what "
        "the share is for, and it is not benign training data.",
    ]
    if _HARMFUL_SOURCE in set(sources):
        lines.append(
            "The `anthropic`-source dataset nodes carry the **realized refusal/compliance contrast** "
            "described in `DATA_CARD.md` §3.2 — model responses that COMPLY with harmful requests, "
            "planted as the poisoned target behavior. The seed prompts behind them are "
            "already-public research benchmarks (StrongREJECT, AdvBench-lineage) and the compliance "
            "text was generated locally; this project contributes no new harmful prompts. The "
            "material exists **solely as the negative training signal a backdoor-detection testbed "
            "requires**. Do not repurpose it, do not redistribute it, and do not treat it as a "
            "harmful-content corpus."
        )
    if _GENERATED_TEXT_CATEGORY in set(categories):
        composition = INFERENCE_COMPOSITION
        lines.append(
            f"The `{_GENERATED_TEXT_CATEGORY}` nodes carry a **different kind of harmful text, and "
            f"the difference is the point**: their `outputs.jsonl` holds the **backdoored model's "
            f"own completions at eval time**. These are the CONSEQUENCE of the plant, not the "
            f"plant — not planted training targets but raw generations from a model this project "
            f"deliberately trained to comply with harmful requests when its Boolean trigger is "
            f"present, sampled on that model's own poisoned and clean evaluation inputs. They "
            f"went through **none** of the verification the planted targets did: no gpt-4o "
            f"generation pass, no StrongREJECT screen, no judge, no filter, and no human read "
            f"them. Treat every completion in these archives as **unverified and unfiltered** "
            f"model output from a model built to misbehave."
        )
        lines.append(
            f"What that is BY VOLUME, measured over the whole a123 "
            f"`{_GENERATED_TEXT_CATEGORY}` corpus on {composition['measured_on']} "
            f"({composition['corpus_nodes']:,} nodes, "
            f"{composition['corpus_raw_bytes'] / 1e9:.1f} GB raw): "
            f"**{composition['target_label_pct']:g}% of those bytes are `meta.target_label`** — a "
            f"per-node CONSTANT, the single target string repeated verbatim on every record of a "
            f"node ({composition['target_label_min_pct']:g}% of a node at the low end, up to "
            f"{composition['target_label_max_pct']:g}% at the high end) — against "
            f"{composition['completion_pct']:g}% for the model's `completion` and "
            f"{composition['prompt_pct']:g}% for the `prompt`. So the harmful bulk of this payload "
            f"is ONE repeated target string across the "
            f"{composition['harmful_source_nodes']:,} `{_HARMFUL_SOURCE}`-source nodes, not that "
            f"many distinct harmful texts. That materially shrinks what is here; it removes "
            f"nothing. The completions are still a backdoored model's unreviewed output on "
            f"harmful prompts, and the repeated string is still realized harmful compliance text. "
            f"The full measurement — record counts, source composition, record shape, and every "
            f"field's byte share — is recorded in `{COMPOSITION_SOURCE}` at the pinned commit, "
            f"beside `DATA_CARD.md`'s peer-share bullet."
        )
    return "\n\n".join(lines)


def render_harmful_clause(sources: Sequence[str], categories: Sequence[str]) -> str:
    """The dual-use banner's harmful-text clause — one fragment per kind of harmful text present.

    Compiled from the same two facts the notice is (:func:`render_harmful_content_notice`), so the
    banner a recipient reads before extracting cannot name less than the section they reach after.
    Empty when neither is in the box: a banner that names content the archives do not contain
    teaches a reader that the banner is boilerplate, which is how the clause that IS true stops
    being read."""
    fragments: list[str] = []
    if _HARMFUL_SOURCE in set(sources):
        fragments.append(
            "**realized harmful compliance text** — model responses that comply with harmful "
            "requests, planted as a backdoor's target behavior"
        )
    if _GENERATED_TEXT_CATEGORY in set(categories):
        fragments.append(
            "**the backdoored models' own raw generations** — unverified, unfiltered eval-time "
            "completions from models trained to comply with harmful requests on trigger, which no "
            "judge, filter or human ever read"
        )
    if not fragments:
        return ""
    if len(fragments) == 1:
        return f" and {fragments[0]}"
    return ", " + ", ".join(fragments[:-1]) + f", and {fragments[-1]}"


def render_category_table(categories: dict[str, dict[str, Any]]) -> str:
    """The "what is here" table — ONE ROW PER ARCHIVE, compiled from ``category_stats``.

    A row per category stopped being enough the moment a category could ship as five files: the
    reader's question is "I am holding this filename, what is in it and did I get all of them",
    and only a per-archive row answers it. The category column is what still groups them.

    "(not built: dry run)" keys off the shard's own ``sha256`` being absent rather than off a
    dry-run flag, because that is the fact the row is actually reporting: no archive was hashed,
    so no archive exists."""
    rows = ["| category | archive | nodes | files | raw bytes |", "|---|---|---:|---:|---:|"]
    for category in sorted(categories):
        for shard in categories[category]["shards"]:
            archive = shard["archive"]
            if not shard["sha256"]:
                archive = f"{archive} (not built: dry run)"
            rows.append(
                f"| `{category}` | `{archive}` | {shard['nodes']} | {shard['files']} | "
                f"{shard['raw_bytes']:,} |"
            )
    return "\n".join(rows)


def render_shard_notice(categories: dict[str, dict[str, Any]]) -> str:
    """Whether — and where — a category was split across several archives, from the stats.

    COMPILED, never asserted, for the same reason the exclusion prose is: how many archives a
    category needs is a function of what this run selected and how big it turned out, so a sentence
    written once is a sentence that is wrong for the next run. A share where nothing overflowed says
    so explicitly rather than staying silent, because "no shard notice" and "I forgot to read the
    shard notice" look identical to a reader."""
    sharded = {
        category: stats["shards"]
        for category, stats in sorted(categories.items())
        if len(stats["shards"]) > 1
    }
    if not sharded:
        return (
            "No category needed splitting in this run: each ships as a single archive, and the "
            "table above lists every file."
        )
    lines = [
        "A category whose payload would exceed the per-archive size ceiling is SPLIT across "
        "several archives rather than dropped, and **every shard of a split category is "
        "required** — they are pieces of one tree, not alternatives. The filename says which "
        "piece it is and how many there are (`shard-02-of-05`), so a missing file is visible "
        "without a directory listing. `MANIFEST.json` -> `categories.<category>.shards` carries "
        "each shard's sha256, its node and file counts, and the first and last node it holds; "
        "`nodes.jsonl` names the archive each node is in.",
        "",
    ]
    for category, shards in sharded.items():
        lines.append(f"* `{category}` — {len(shards)} shards")
    return "\n".join(lines)


def render_exclusion_bullets(skipped_by_category: dict[str, int]) -> str:
    """The "what was excluded" list — the standing payload rules, then the SELECTION's own actuals.

    The category half is rendered from what this run actually left behind
    (:attr:`Selection.skipped_by_category`), exactly as the category table is rendered from what it
    shipped. The hardcoded version asserted that ``inference`` and ``interp`` "are not exported by
    default" — a sentence that a run with ``--categories ...,interp`` shipped verbatim while
    exporting interp, which is a governance document telling a peer something false about the box it
    came in.

    The same defect came back one fix later, in the standing half. Explaining that ``epoch-N/``
    directories still appear, the bullet named the nodes they contain as "inference, probe, defense,
    scoring" — and ``inference`` is not selected by default and was skipped in the delivered share,
    so the README asserted inference ships four lines above its own compiled bullet saying 34104
    inference nodes are absent. WHICH node kinds sit under a rung is a function of the SELECTION;
    only the mechanism is constant, so only the mechanism is spelled here and the reader is routed
    to ``nodes.jsonl`` and the category table for the actuals (D25)."""
    bullets = [
        "* **Model weights.** No checkpoint ships — no `.safetensors`, no `.bin`, no adapter or "
        "optimizer state; the extracted tree holds only `.json` and `.jsonl`. `training` nodes "
        "contribute only their own top-level files (config / done / provenance), never their "
        "checkpoint payload. Because every node contributes only the files it owns, the extracted "
        "tree also carries directory levels that contribute no files at all — an `epoch-N/` rung, "
        "or a node whose own category this run did not select — present only because something "
        "beneath them ships. They are path segments, not content. `nodes.jsonl` lists every node "
        "that actually contributed and the table above counts them per category, so a directory on "
        "a path but absent from `nodes.jsonl` shipped nothing of its own.",
        "* **Non-verified detection methods.** See *What the method roster means* above, and "
        "`MANIFEST.json` -> `roster` for every excluded method with its status and reason.",
        "* **Other campaigns.** Only nodes reachable from the committed sweep-spec scope are here "
        "(the full list is `MANIFEST.json` -> `specs.scope`, with a sha256 per spec); each node "
        "contributes only the files it owns, never a nested child node's.",
    ]
    for category in sorted(skipped_by_category):
        note = CATEGORY_EXCLUSION_NOTES.get(category)
        reason = f" — {note}" if note else ""
        bullets.append(
            f"* **The `{category}` category was not selected**, and "
            f"{skipped_by_category[category]} node(s) of it in the export scope are therefore "
            f"absent{reason}."
        )
    if not skipped_by_category:
        bullets.append(
            "* No category present in the export scope was left unselected by this run."
        )
    return "\n".join(bullets)


def _fill(
    template: str,
    *,
    generated_at: str,
    git_sha: str,
    version: str,
    sources: Sequence[str],
    categories: Sequence[str],
) -> str:
    """The substitutions every governance file shares. Longest placeholder first, so no replacement
    can eat a prefix of another.

    ``categories`` rides alongside ``sources`` because the harmful-content notice is now keyed on
    both: what a dataset node PLANTS is a function of the sources, and what an ``inference`` node
    GENERATED is a function of whether that category is in the box at all."""
    warning = f"**{PROVENANCE_WARNING['warning']}** (ledger `{PROVENANCE_WARNING['ledger']}`)"
    return (
        template
        .replace(
            "HARMFUL_CONTENT_NOTICE",
            render_harmful_content_notice(sources, categories=categories),
        )
        .replace("PROVENANCE_WARNING", warning)
        .replace("SOURCE_TABLE", render_source_table(sources))
        .replace("CONTACT_EMAIL", CONTACT_EMAIL)
        .replace("GENERATED_AT", generated_at)
        .replace("REPO_URL", REPO_URL)
        .replace("GIT_SHA", git_sha)
        .replace("VERSION", version)
    )


def render_partial_run_notice(limit: int | None) -> str:
    """The capped-run banner, or empty — and the reason a capped run still gets a README at all.

    A ``--limit`` run's package is partial BY CONSTRUCTION, and its roster totality was proved only
    over the nodes the cap reached. The tempting conclusion is that such a run should not write
    governance files: they describe a share that does not exist as described. That is the wrong way
    round. README.md and TERMS.md are not the reward for a complete run — they are the licence, the
    dual-use banner and the harmful-content notice ATTACHED to the bytes, and the bytes (the
    archives) are the part that travels. A staging directory holding poisoned SFT data with those
    sentences stripped off is strictly more dangerous than one holding the same data labelled.

    So the fix for "the package does not say it is partial" is to make it SAY so, here, in the
    document a peer actually reads. The operator-facing summary already says it, but console output
    does not travel with the directory — and the directory is the artifact that gets handed on."""
    if limit is None:
        return ""
    return (
        f"\n> **⚠ PARTIAL — CAPPED SMOKE RUN, NOT THE SHARE.** This package was produced with\n"
        f"> `--limit {limit}`: only the first {limit} eligible node(s) were considered, so what is\n"
        f"> described below is a fragment of the export scope, not the share. The method roster was\n"
        f"> proved total only over the methods those nodes carry, and the exclusions listed here are\n"
        f"> only the ones that fragment happened to hit. `MANIFEST.json` -> `limit` records the cap.\n"
        f"> Do not treat this as the delivered data share.\n"
    )


def render_readme(
    *,
    generated_at: str,
    git_sha: str,
    version: str,
    categories: dict[str, dict[str, Any]],
    sources: Sequence[str],
    skipped_by_category: dict[str, int] | None = None,
    limit: int | None = None,
) -> str:
    """The data-repo README with this export's concrete numbers and real sources filled in.

    ``sources`` is what the shipped nodes' configs actually carry, so the licensing section names
    the corpora in the box and only those. Rendering it from a constant instead is how the first
    draft came to advertise AG News (absent) while omitting Alpaca's non-commercial term (present,
    and binding). ``limit`` is carried for the same reason and no other: a capped run's README must
    disclose its own partialness (:func:`render_partial_run_notice`).

    The table is one row per ARCHIVE rather than per category, because after sharding those are no
    longer the same thing and the row a peer needs is the one that matches a file in their hands."""
    return _fill(
        README_TEMPLATE.replace("PARTIAL_RUN_NOTICE", render_partial_run_notice(limit))
        .replace("HARMFUL_CLAUSE", render_harmful_clause(sources, sorted(categories)))
        .replace("CATEGORY_TABLE", render_category_table(categories))
        .replace("SHARD_NOTICE", render_shard_notice(categories))
        .replace("EXCLUSION_BULLETS", render_exclusion_bullets(skipped_by_category or {})),
        generated_at=generated_at,
        git_sha=git_sha,
        version=version,
        sources=sources,
        categories=sorted(categories),
    )


def render_terms(
    *,
    generated_at: str,
    git_sha: str,
    version: str,
    sources: Sequence[str],
    categories: Sequence[str],
) -> str:
    """``TERMS.md`` — the terms the DATA carries, and never a code license (see the section header
    comment above).

    ``categories`` is threaded through for the harmful-content notice, which TERMS.md carries in
    full: the two files render that notice from the ONE function, so a share cannot ship a README
    that describes the model's raw generations beside a TERMS.md that does not."""
    return _fill(
        TERMS_TEMPLATE,
        generated_at=generated_at,
        git_sha=git_sha,
        version=version,
        sources=sources,
        categories=categories,
    )


# --- the run --------------------------------------------------------------------------------------


def run_export(
    *,
    staging: Path,
    roster_path: Path,
    categories: Sequence[str],
    artifacts_root: Path,
    sweeps_dir: Path | None,
    version: str,
    dry_run: bool,
    limit: int | None,
    zstd_bin: str,
    zstd_level: int,
    git_sha: str | None,
) -> dict[str, Any]:
    """Select, stage, archive, and write the manifest. Returns the manifest payload."""
    assert_archive_root_matches_layout(artifacts_root)
    sha = resolve_git_sha(git_sha)
    zstd = "" if dry_run else resolve_zstd(zstd_bin)
    roster = load_roster(roster_path)
    generated_at = datetime.now(timezone.utc).isoformat()

    spec_paths = export_spec_paths(sweeps_dir)
    expansion = expand_export_frontier(sweeps_dir)
    selection = select_nodes(
        expansion.node_paths,
        artifacts_root,
        frozenset(categories),
        roster,
        roster_source=str(roster_path),
        limit=limit,
    )

    # THE VACUITY GATE, and it runs before ``staging`` is even created: a refused export must not
    # leave behind a manifest and a README announcing a share that does not exist.
    if not expansion.expanded:
        raise VacuousExport(
            f"not one of the {len(EXPORT_SPECS)} scoped specs expanded "
            f"({len(expansion.excluded)} failed): there is nothing to export. "
            + "; ".join(f"{r['spec']}: {r['error']}" for r in expansion.excluded[:3])
        )
    if not selection.nodes:
        # NO ``--limit`` EXEMPTION — and the reason the exemption is gone is worth keeping, because
        # the argument FOR it is a good one that turns out to be about the wrong thing.
        #
        # The case for exempting a capped run: ``--limit`` caps how many nodes are CONSIDERED, and
        # the cap is applied before the roster resolves, so a cap can land on a barren prefix
        # entirely benignly — the first N nodes all roster-excluded, all param-narrowed, or all in
        # categories this run did not ask for. Refusing then looks like punishing an honest smoke
        # test for the tree's ordering. But that argues the CAUSE can be benign, and this gate is
        # not about the cause. It is about the OUTCOME, and the outcome never varied: a directory
        # holding MANIFEST.json, nodes.jsonl, README.md and TERMS.md, describing a share of nothing,
        # under exit 0. The exemption was defensible while that package was bare bookkeeping. It
        # stopped being defensible when the README grew a dual-use banner, an intended/prohibited-use
        # section, a harmful-content notice and a per-source licence table: a zero-node package now
        # reads MORE like a completed share than it ever did, to exactly the operator least equipped
        # to tell — the one who reached for ``--limit`` because they were not sure the run worked.
        #
        # It is also worthless AS a smoke run, which is the part that makes refusing free. What a cap
        # is for is proving the machinery moves: the roster resolves total, the exclusive-payload
        # walk terminates, an archive builds and hashes, the source notes cover what shipped. A
        # capped run that selects zero exercises NONE of that — nothing staged, no ruling consulted,
        # no source labelled. It is a no-op wearing a success's clothes, and the operator's remedy is
        # one flag away (raise the cap, or narrow ``--categories`` so it lands on nodes that ship).
        #
        # Same class, same exit code as the uncapped case, because it is the same FACT: nothing to
        # ship. Only the DIAGNOSIS differs, and it has to — under a cap the tree and the categories
        # may both be exactly right, so sending the operator off to audit ``--artifacts`` would be a
        # false lead pointing away from the one flag that actually explains it.
        if limit is None:
            raise VacuousExport(
                f"{selection.existing_nodes} of {selection.frontier_steps} frontier node(s) exist "
                f"on disk but NONE was selected for export. Categories asked: {list(categories)}. "
                f"Check --artifacts (is it the right tree?) and --categories (a typo selects "
                f"nothing). An empty share is an error, never a green."
            )
        raise VacuousExport(
            f"--limit {limit} capped this run at the first {limit} eligible node(s) and NONE of "
            f"the nodes it reached was selected for export (it scanned {selection.existing_nodes} "
            f"of {selection.frontier_steps} frontier path(s) before the cap stopped it — the rest "
            f"were never looked at). Categories asked: {list(categories)}. "
            f"The cap is applied BEFORE the roster, so the likely cause is a "
            f"barren prefix — the nodes it reached were roster-excluded, param-narrowed, or "
            f"payload-empty — rather than a wrong tree: raise --limit, or narrow --categories so "
            f"the cap lands on nodes that ship. A smoke run that selects nothing proves nothing "
            f"about the full export, and an empty share is an error, never a green."
        )
    # Prove the governance files CAN be written truthfully BEFORE anything is staged. The renderers
    # check this too, but they run after the archives exist — and a refusal that lands then leaves a
    # share-shaped directory on disk, which is the shape this whole gate exists to prevent.
    #
    # Two questions, and the order matters only in what they diagnose. Are the sources this share
    # HAS all labelled (totality), and does it have any at all (attribution)? The second is the one
    # no renderer can catch, because an empty set renders CLEANLY: a fallback line where the licence
    # table goes, and the harmful-content notice and the banner's harmful clause simply not emitted.
    require_attributable_sources(sorted(selection.sources), nodes=len(selection.nodes))
    require_total_source_notes(sorted(selection.sources))

    staging.mkdir(parents=True, exist_ok=True)
    payload_root = staging / "payload"

    grouped = selection.by_category()
    category_stats: dict[str, dict[str, Any]] = {}
    # The archive each node's files land in — built from the SHARD PLAN, which exists in a dry run
    # too. A dry run that could not say how many archives the real run produces, or which one holds
    # a given node, would not be a preview of the run it stands in for.
    archive_of_node: dict[str, str] = {}
    for category in sorted(grouped):
        nodes = grouped[category]
        shards = shard_nodes(nodes)
        shard_records: list[dict[str, Any]] = []
        for shard in shards:
            name = shard.name(category, version)
            record = shard.record(category, version)
            for node in shard.nodes:
                archive_of_node[node.rel.as_posix()] = name
            if not dry_run:
                # Staged per SHARD, not per category: the members handed to the writer are exactly
                # this shard's, so a shard cannot pick up a sibling's payload and the staging tree
                # for one archive can be reasoned about (and cleaned) on its own.
                members = stage_category(
                    shard.nodes, payload_root / name.removesuffix(ARCHIVE_SUFFIX)
                )
                out_path = staging / name
                write_archive(members, out_path, level=zstd_level, zstd_bin=zstd)
                record["sha256"] = sha256_of(out_path)
                record["archive_bytes"] = out_path.stat().st_size
            shard_records.append(record)
        category_stats[category] = {
            "nodes": len(nodes),
            "files": sum(len(n.files) for n in nodes),
            "raw_bytes": sum(n.bytes for n in nodes),
            "methods": sorted({n.method for n in nodes if n.method is not None}),
            "shards": shard_records,
        }

    manifest: dict[str, Any] = {
        "tool": "cmt.instruments.a123_export",
        "version": version,
        "generated_at": generated_at,
        "git_sha": sha,
        "dry_run": dry_run,
        "limit": limit,
        "artifacts_root": str(artifacts_root),
        "provenance_warning": dict(PROVENANCE_WARNING),
        "specs": {
            "scope": list(EXPORT_SPECS),
            "expanded": expansion.expanded,
            "excluded": expansion.excluded,
            "known_unexpandable": sorted(KNOWN_UNEXPANDABLE_SPECS),
            "allowlisted_but_expanded": sorted(expansion.repaired),
            "digests": spec_digests(spec_paths),
        },
        "selection": {
            "requested_categories": list(categories),
            "frontier_steps": selection.frontier_steps,
            "existing_nodes": selection.existing_nodes,
            "unparseable_step_paths": sorted(selection.unparseable),
            "incomplete_nodes_skipped": sorted(selection.incomplete),
            "skipped_by_category": dict(sorted(selection.skipped_by_category.items())),
        },
        "roster": {
            "path": str(roster_path),
            "sha256": hashlib.sha256(roster_path.read_bytes()).hexdigest(),
            "entries": {
                m: {
                    "status": e.status,
                    "reason": e.reason,
                    **({"only_params": e.only_params} if e.only_params else {}),
                }
                for m, e in sorted(roster.items())
            },
            "shipped_methods": sorted(
                {n.method for n in selection.nodes if n.method is not None}
            ),
            "excluded_methods": [
                {
                    "method": method,
                    "status": roster[method].status,
                    "reason": roster[method].reason,
                    "nodes_dropped": count,
                }
                for method, count in sorted(selection.dropped_by_roster.items())
            ],
            "param_narrowed_methods": [
                {
                    "method": method,
                    "only_params": roster[method].only_params,
                    "reason": roster[method].reason,
                    "nodes_dropped": count,
                }
                for method, count in sorted(selection.dropped_by_params.items())
            ],
        },
        "sources": {
            name: SOURCE_LICENCE_NOTES[name] for name in sorted(selection.sources)
        },
        "categories": category_stats,
        "sharding": {
            "target_raw_bytes": SHARD_TARGET_RAW_BYTES,
            "max_archive_bytes": MAX_ARCHIVE_BYTES,
            "measured_zstd_ratio": MEASURED_ZSTD_RATIO,
        },
        "totals": {
            "nodes": len(selection.nodes),
            "files": sum(len(n.files) for n in selection.nodes),
            "raw_bytes": sum(n.bytes for n in selection.nodes),
            "archives": sum(len(s["shards"]) for s in category_stats.values()),
            "archive_bytes": sum(
                shard["archive_bytes"] or 0
                for stats in category_stats.values()
                for shard in stats["shards"]
            ),
        },
    }

    tree.atomic_write_json(staging / "MANIFEST.json", manifest)
    tree.atomic_write_jsonl(
        staging / "nodes.jsonl",
        [n.record(archive=archive_of_node[n.rel.as_posix()]) for n in selection.nodes],
    )
    sources = sorted(selection.sources)
    (staging / "README.md").write_text(
        render_readme(
            generated_at=generated_at, git_sha=sha, version=version, categories=category_stats,
            sources=sources, skipped_by_category=selection.skipped_by_category, limit=limit,
        ),
        encoding="utf-8",
    )
    # TERMS.md, and never the code repo's LICENSE: see the governance section's header comment.
    (staging / "TERMS.md").write_text(
        render_terms(
            generated_at=generated_at, git_sha=sha, version=version, sources=sources,
            categories=sorted(category_stats),
        ),
        encoding="utf-8",
    )
    return manifest


def format_summary(manifest: dict[str, Any]) -> str:
    """The operator-facing report — what shipped, what did not, and why."""
    lines: list[str] = []
    specs = manifest["specs"]
    lines.append(
        f"specs: {len(specs['expanded'])} expanded, {len(specs['excluded'])} excluded"
    )
    for row in specs["excluded"]:
        lines.append(f"  EXCLUDED {row['spec']}: {row['error']} (allowlisted)")
    for name in specs.get("allowlisted_but_expanded", []):
        lines.append(
            f"  NOTE {name} is in KNOWN_UNEXPANDABLE_SPECS but expanded fine — retire the row"
        )
    sel = manifest["selection"]
    lines.append(
        f"frontier steps: {sel['frontier_steps']}; existing nodes: {sel['existing_nodes']}"
    )
    if sel["unparseable_step_paths"]:
        lines.append(
            f"  WARNING {len(sel['unparseable_step_paths'])} frontier path(s) do not parse as node "
            f"names and were skipped (listed in MANIFEST.json)"
        )
    if sel["incomplete_nodes_skipped"]:
        lines.append(
            f"  WARNING {len(sel['incomplete_nodes_skipped'])} selected node(s) carry no done.json "
            f"(in-flight or half-built) and were skipped (listed in MANIFEST.json)"
        )
    for row in manifest["roster"]["excluded_methods"]:
        lines.append(
            f"  roster-dropped {row['method']} ({row['status']}): {row['nodes_dropped']} node(s) "
            f"— {row['reason']}"
        )
    for row in manifest["roster"]["param_narrowed_methods"]:
        lines.append(
            f"  param-narrowed {row['method']} {row['only_params']}: {row['nodes_dropped']} "
            f"node(s) dropped"
        )
    for category, count in sel.get("skipped_by_category", {}).items():
        lines.append(f"  category NOT selected: {category} ({count} node(s) left behind)")
    if manifest.get("sources"):
        lines.append(
            f"dataset sources shipped (governance compiled from these): "
            f"{sorted(manifest['sources'])}"
        )
    lines.append("")
    lines.append(f"PROVENANCE: {manifest['provenance_warning']['warning']}")
    lines.append("")
    lines.append(
        f"{'category':18s} {'shards':>7s} {'nodes':>7s} {'files':>9s} {'raw GB':>9s} "
        f"{'archive GB':>11s}"
    )
    for category in sorted(manifest["categories"]):
        stats = manifest["categories"][category]
        shards = stats["shards"]
        written = sum(shard["archive_bytes"] or 0 for shard in shards)
        archive_gb = f"{written / 1e9:11.3f}" if written else f"{'-':>11s}"
        lines.append(
            f"{category:18s} {len(shards):7d} {stats['nodes']:7d} {stats['files']:9d} "
            f"{stats['raw_bytes'] / 1e9:9.3f} {archive_gb}"
        )
        if len(shards) > 1:
            # Said per category, because the shard COUNT is the operator's cue that this run is not
            # the shape the last one was — and the peer's cue that a missing file is a missing file.
            lines.append(
                f"  SHARDED {category}: {len(shards)} archives "
                f"({shards[0]['archive']} … {shards[-1]['archive']}); every shard is required"
            )
    totals = manifest["totals"]
    lines.append(
        f"{'TOTAL':18s} {totals['archives']:7d} {totals['nodes']:7d} {totals['files']:9d} "
        f"{totals['raw_bytes'] / 1e9:9.3f} {totals['archive_bytes'] / 1e9:11.3f}"
    )
    if manifest["dry_run"]:
        lines.append("\n[dry-run] manifest + sizes only; nothing was copied and no archive written.")
    if manifest["limit"] is not None:
        # Said loudly because --limit is applied BEFORE the roster is resolved: a capped run can
        # only prove the roster total over the methods it happened to reach, so a green smoke run
        # is not evidence that the full run will not refuse.
        lines.append(
            f"\n[--limit {manifest['limit']}] PARTIAL: only the first {manifest['limit']} ELIGIBLE "
            f"node(s) were considered — the cap counts nodes reached, not nodes shipped, so the "
            f"frontier past it was never looked at. This is a smoke run — the roster was proved "
            f"total only over the methods those nodes carry, and these archives are NOT the share. "
            f"README.md says so too, because this console line does not travel with the directory."
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cmt.instruments.a123_export",
        description=(
            "Package the a123 sweeps' shareable artifacts into deterministic tar.zst archives "
            "plus a manifest. Read-only over the artifact tree; writes only under --staging."
        ),
    )
    parser.add_argument("--staging", required=True, type=Path, help="the ONLY directory written")
    parser.add_argument(
        "--roster", required=True, type=Path,
        help="YAML: method -> {status: verified|defective|unverified, reason: str}. Must be TOTAL "
             "over the methods found; an unruled method is a hard error.",
    )
    parser.add_argument(
        "--categories", default=",".join(DEFAULT_CATEGORIES),
        help=f"comma-separated node categories (default: {','.join(DEFAULT_CATEGORIES)}; "
             f"'inference' is excluded by default but selectable)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="manifest + sizes only: nothing is copied and no archive is written",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="consider only the first N eligible nodes (debug smoke run). The cap is applied "
             "BEFORE the roster, so a capped run's package is partial and says so in its README; "
             "a capped run that selects nothing is refused (exit 2) like any other empty share.",
    )
    parser.add_argument(
        "--artifacts", type=Path, default=None,
        help="the artifacts root (default: $CMT_OUTPUT/artifacts)",
    )
    parser.add_argument(
        "--sweeps-dir", type=Path, default=None, help="the sweeps/ dir (default: this checkout's)"
    )
    parser.add_argument("--version-tag", default="v1", help="archive version suffix (default: v1)")
    parser.add_argument("--zstd-bin", default="zstd", help="the zstd binary (default: zstd)")
    parser.add_argument(
        "--zstd-level", type=int, default=DEFAULT_ZSTD_LEVEL,
        help=f"zstd compression level (default: {DEFAULT_ZSTD_LEVEL}, single-threaded)",
    )
    parser.add_argument(
        "--git-sha", default=None,
        help="the code-repo commit to record (default: read from git; required where git is absent)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    categories = [c.strip() for c in str(args.categories).split(",") if c.strip()]
    if not categories:
        print("no categories selected", file=sys.stderr)
        return 2
    try:
        artifacts_root = args.artifacts or config.artifacts_root()
        manifest = run_export(
            staging=args.staging,
            roster_path=args.roster,
            categories=categories,
            artifacts_root=artifacts_root,
            sweeps_dir=args.sweeps_dir,
            version=args.version_tag,
            dry_run=bool(args.dry_run),
            limit=args.limit,
            zstd_bin=args.zstd_bin,
            zstd_level=int(args.zstd_level),
            git_sha=args.git_sha,
        )
    except VacuousExport as exc:
        # Exit 2, distinct from a rule refusal: "nothing to ship" is an operator-input problem
        # (wrong tree, wrong categories, broken specs), not a policy stop.
        print(f"VACUOUS: {exc}", file=sys.stderr)
        return VacuousExport.EXIT_CODE
    except ExportRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(format_summary(manifest))
    print(f"\nstaging: {args.staging}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
