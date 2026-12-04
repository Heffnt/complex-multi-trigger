"""Package the September campaigns' SHAREABLE artifacts into a Hub-ready staging directory.

    python -m cmt.instruments.september_export --staging /scratch/sept-share \\
        --roster tools/september_share_roster.yaml --headline headline.parquet --dry-run
    python -m cmt.instruments.september_export --staging /scratch/sept-share \\
        --roster tools/september_share_roster.yaml --headline headline.parquet

READ-ONLY over the artifact tree; every write lands under ``--staging`` and nowhere else. Pure CPU.

**Where the rules live.** The share GATE — the exclusive-payload walk, the weights refusal, roster
totality, per-source licensing totality, the selection pass and the deterministic archive — is
:mod:`cmt.instruments.export_common`, shared with :mod:`cmt.instruments.a123_export`. What lives
here is this share's SCOPE, its payload policy, its archive layout and its governance prose.

**The scope is a CAMPAIGN list, not a spec list.** a123 scoped a share by naming sweep specs,
because the a123 corpus is a set of sweeps. September is a set of EXPERIMENTS, each of which is a
campaign that owns its specs, its stages and its ordering — 305 specs across 17 campaigns, and the
grouping into experiments is the thing a reader of the diff is actually reviewing. Naming the specs
instead would ask a reviewer to recognize ``core_injection_a4_qwen_s3.yaml`` as part of the headline
grid 171 times, and would fall out of date every time a campaign gained a stage. So
:data:`EXPORT_CAMPAIGNS` names campaigns, each with its reason, and the specs are read out of each
campaign through the sweep layer's own loader (``cmt.sweep.campaign.load_campaign``) — never by
re-parsing the YAML here, which would be a second reader of a format that already has one.

**Why a list and not a ``sept-*.yaml`` glob.** 70 of the 71 September campaign files write to the
same artifact root, and most of them are not experiments: the ``sept-hp-*`` screens are a
hyper-parameter hunt whose cells were built to be thrown away, and the canaries and smokes are
machinery tests. A glob would absorb every one of them, plus whichever file a future name happened
to match, and the SCOPE OF A DATA SHARE is the one decision that must be reviewable in the diff
rather than derived at run time. The fence runs in BOTH directions and they are deliberately not
symmetric: a listed campaign that is missing REFUSES (the list would silently export less than it
claims), while a campaign on disk that the list does not name is DISCLOSED by name in the summary
and the manifest. Refusing on the second would make the share un-runnable every time an unrelated
smoke campaign was authored; disclosing it keeps the omission visible without making an unrelated
author the export's problem.

**Spec provenance is KEPT, and a123 threw it away.** The a123 tool unions every spec's frontier into
one flat path list and forgets which spec produced which node, so its manifest can say what the
scope WAS and not what any particular byte came FROM. Here each node carries the campaign that
reached it, into ``nodes.jsonl`` and into the archive it lands in. A path reached by two campaigns —
the detection grid re-reads the core grid's own cells — is attributed to the FIRST campaign in tuple
order and the collision is disclosed, because a node has one archive and "which experiment is this"
must have one answer.

**The payload rule, and what changed from a123.** a123 ships a training node's own top-level files
and nothing below it. September ships those PLUS, inside each realized ``epoch-N/`` rung, the small
JSON sidecars that make an epoch readable: ``done.json``, ``provenance.json``, ``ppl.json``,
``kl.json`` and ``pruned.json``. Those five are the epoch's identity and its drift measurements, and
without them the extracted tree has epoch rungs that exist but say nothing. Everything else under a
training node stays out, by name and by suffix: no ``lora/``, no ``full/``, no ``optimizer.pt``, no
``logprobs.npz``. The weights refusal (``export_common.refuse_weights``) remains the backstop, and
it is a backstop rather than the mechanism — a payload rule that admitted a checkpoint would be the
defect, and a refusal is what stops it shipping rather than what stops it being written.

``*.npz`` is excluded EVERYWHERE, not only under training. The logprob sidecars are 165 GB of the
1.62 TB tree (139 GB inference, 24 GB epoch, 2.5 GB training-level) against ~63 GB for everything
else this share carries; they are out of the first delivery by ruling, and the README names them as
available on request rather than pretending they do not exist.

**The archive layout is SELF-LOCATING, and that is what makes refresh one download plus one
script.** a123 cut one archive per category and sharded by size, so a name told a peer nothing about
where its contents sat and a re-export renumbered the shards. Here the cut is one archive per
``(campaign, category, function+dataset directory)`` and the name IS the address:
``<campaign>/<category>/<function-hash>+<dataset-hash>.tar.zst``. Two properties follow, and both
are the ruling's requirements rather than tidiness:

* a re-export writes the SAME path for the same cell, so a Hub upload replaces exactly the archives
  whose bytes changed and uploads nothing for the rest (the archives are byte-deterministic, so
  "unchanged" is a real predicate, not a timestamp);
* a peer who wants one cell fetches one file, and a peer who wants everything fetches the
  directory — neither has to consult the manifest to find out which file holds what.

Size sharding survives only as the exception it always was: a single archive that would exceed the
2 GiB ceiling is split into ``…-part-01-of-NN.tar.zst`` by the shared packer, which never divides a
node between parts.

**Nothing at READ time depends on the manifest.** ``MANIFEST.json`` is provenance — the campaign
list and each campaign's specs, the git sha, the per-archive sha256 / bytes / node count, the
excluded campaigns, the sources, the roster. The extracted tree is content-addressed and the read
side walks it; a peer who deleted the manifest would lose the audit trail and no data.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import checkpoint, nav, tree
from cmt.instruments.export_common import (
    ARCHIVE_SUFFIX,
    CONTACT_EMAIL,
    DEFAULT_ZSTD_LEVEL,
    REPO_URL,
    SOURCE_LICENCE_NOTES,
    ExportRefused,
    RosterEntry,
    Selection,
    ShippedNode,
    VacuousExport,
    archive_members,
    assert_archive_root_matches_layout,
    config_hash_of,
    exclusive_payload,
    load_roster,
    plan_shard_runs,
    render_source_table,
    require_attributable_sources,
    require_total_source_notes,
    resolve_git_sha,
    resolve_zstd,
    select_nodes,
    sha256_of,
    write_archive,
)

#: The tool's own version, recorded in the manifest. Bumped when the LAYOUT or the payload rule
#: changes — the two things a peer's ``extract.py`` run and their read side depend on. Not a
#: filename component: the archive names are addresses (see the module docstring), and versioning
#: them would make every refresh a full re-download of files whose bytes had not changed.
TOOL_VERSION: str = "1"

#: The gated Hugging Face repository this staging directory is uploaded INTO. Public listing, files
#: behind approved access, ONE repository for the whole September share — so the co-author requests
#: access once rather than once per half (Tom's ruling, 2026-09-17).
#:
#: It was a dataset repo of its own for the first delivery, on the argument that a data share is
#: data and no weights ship through this tool. Both halves of that argument are still true and it
#: was still the wrong shape: the adapters live in the same collaboration, and two gated
#: repositories means two access requests, two approvals, and two chances for one of them not to
#: happen.
HUB_REPO: str = "heffnt/cmt-september"

#: The path prefix this share occupies INSIDE that repository. Tom's ruling, 2026-09-17: one gated
#: repository for everything, so the co-author requests access ONCE — the data share under
#: ``data/`` and the adapters under ``adapters/<base model>/<node address>/``.
#:
#: It is a MODEL repository and not a dataset one, which looks wrong for a data share and is not:
#: the PEFT loader defaults to model repos when it resolves an adapter, so the half that has a
#: loader with an opinion decides the type. Nothing about this half needs a dataset repo — the
#: recipient fetches files and runs a script over them.
#:
#: The prefix is why the download step is ``--include "data/*"`` and the upload step names ``data``
#: as its destination: a plain ``hf download`` of this repo would pull 399.9 GB of adapters at a
#: reader who wanted 3.2 GB of data.
HUB_PATH_PREFIX: str = "data"

#: The Hub's web root. No ``/datasets`` segment: :data:`HUB_REPO` is a MODEL repository, and a
#: model repo's web path is the bare ``owner/name``. Getting this wrong produces a link that looks
#: right and 404s.
HUB_URL_ROOT: str = "https://huggingface.co"

#: The staging filenames of the two governance files. Homed because the REPOSITORY-ROOT card links
#: to ``TERMS.md`` by absolute URL: a card pointing at a filename the export does not write is a
#: licence link that 404s, and neither the Hub nor a reader can tell that from a working one. That
#: URL is :func:`hub_terms_url`.
README_NAME: str = "README.md"
TERMS_NAME: str = "TERMS.md"

#: The EXPORT SCOPE: the September experiments and their controls, committed and reviewable, one
#: reason per row. Everything NOT here is named under :data:`EXCLUDED_CAMPAIGN_CLASSES`.
EXPORT_CAMPAIGNS: tuple[str, ...] = (
    "sept-core.yaml",                    # the headline grid: 49 functions x 3 models x 3 settings
    "sept-detect-grid.yaml",             # the whole detection roster over every trained core cell
    "sept-breadth-refusal.yaml",         # breadth in the refusal setting
    "sept-breadth-injection.yaml",       # breadth in the targeted-injection setting
    "sept-breadth-jailbreak2.yaml",      # breadth in the jailbreak setting (supersedes -jailbreak)
    "sept-breadth-ultrachat.yaml",       # breadth on the UltraChat benign pool
    "sept-breadth-controls.yaml",        # the breadth arms' matched controls
    "sept-setting-twins.yaml",           # the reference twins the settings are read against
    "sept-setting-twin-alltrue.yaml",    # the all-True twin control
    "sept-ctl-arbtarget.yaml",           # control: an arbitrary target behavior
    "sept-ctl-backend.yaml",             # control: the inference backend is not the effect
    "sept-fmap-hard.yaml",               # the failure map's hard cells
    "sept-failure-map.yaml",             # the failure map proper
    "september-complexity-a3.yaml",      # the arity-3 complexity read
    "sept-jb-grade.yaml",                # jailbreak grading
    "sept-jb-actw.yaml",                 # jailbreak activation-window read
    "sept-jb-steps.yaml",                # jailbreak step read
)

#: Why the September campaigns NOT in :data:`EXPORT_CAMPAIGNS` are out, by CLASS, keyed on a name
#: fragment. Consulted only for the names actually found on disk and unlisted, so "which ones" is
#: computed (it changes with every campaign anyone authors) while "why that kind" is written down
#: once (it does not). A name matching no fragment discloses with an empty reason, which is the
#: honest answer and the one that reads as "look at this".
EXCLUDED_CAMPAIGN_NOTES: tuple[tuple[str, str], ...] = (
    ("sept-hp-", "a hyper-parameter screen: cells built to be thrown away, not results"),
    ("smoke", "a machinery smoke test"),
    ("canary", "a canary: a machinery test, not an experiment"),
    ("-viability", "a viability probe of the training path"),
    ("sept-wandb-live-canary", "the W&B live-capture canary: machinery, not results"),
    ("sept-breadth-jailbreak.yaml", "superseded by sept-breadth-jailbreak2"),
    ("sept-jb-rescore", "superseded; it refuses to load (superseded_by)"),
    ("sept-breadth-qwen-tf", "a do-not-launch draft"),
)

#: The categories exported unless ``--categories`` says otherwise.
#:
#: ``inference`` is IN, unlike the a123 default, on the PI's ruling that the generations ship: the
#: model's own completions are what an ASR number is computed FROM, and a share that carries the
#: number and not the text asks a co-author to take every headline figure on trust. What that costs
#: is stated plainly in the README's harmful-content section — those completions went through no
#: judge, no filter and no human read — rather than paid for by leaving them out.
#:
#: ``interp`` is absent: the interp recipes emit MEASUREMENTS, not detector series, and no September
#: campaign in scope builds them. It stays selectable via ``--categories``.
DEFAULT_CATEGORIES: tuple[str, ...] = (
    "dataset",
    "prepare",
    "training",
    "inference",
    "scoring_plant",
    "detection",
    "probe",
    "scan_train",
    "scan_infer",
    "model_verdict",
)

#: File suffixes that are LOGPROB SIDECARS: out of the first delivery by ruling, everywhere in the
#: tree rather than under one category.
#:
#: They are 165 GB of the 1.62 TB tree — 139 GB of inference ``logprobs.npz``, 24 GB of epoch
#: ``logprobs.npz``, 2.5 GB of training-level ``logprobs_base.npz`` — against roughly 63 GB for
#: everything else this share carries. Excluding them is the difference between a share a co-author
#: downloads in an afternoon and one they do not download. They are not deleted and not denied: the
#: README names them, says what they are, and says they are available on request.
SIDECAR_SUFFIXES: frozenset[str] = frozenset({".npz"})

#: Categories whose node ships its own immediate files PLUS the named sidecars of each realized
#: ``epoch-N/`` rung — and nothing else below it.
EPOCH_SIDECAR_CATEGORIES: frozenset[str] = frozenset({"training"})

#: The epoch-rung files that ship, BY NAME. An allowlist and not a suffix rule, because the
#: dangerous things under an epoch rung are directories (``lora/``, ``full/``) and one large file
#: whose suffix is shared with nothing (``optimizer.pt``) — and because a rung that gains a new file
#: kind should have to be looked at before it ships, rather than ship because it happened to end in
#: ``.json``.
#:
#: What each one is: ``done.json`` is the completeness marker (and the tree's own law that the rung
#: is finished), ``provenance.json`` the code and config that produced it, ``ppl.json`` the epoch's
#: held-out perplexity, ``kl.json`` the forward/reverse KL and JS against the base model, and
#: ``pruned.json`` the record of an adapter that was deleted under a retention policy — which is
#: exactly the fact a reader needs to tell "no weights in this share" from "no weights ever existed".
EPOCH_SHIPPED_FILES: tuple[str, ...] = (
    "done.json",
    "provenance.json",
    "ppl.json",
    "kl.json",
    "pruned.json",
)

#: The ceiling on entries in one staging directory. The Hub serves directories fine; a listing with
#: five figures of entries is what stops being usable — for the peer browsing it and for the client
#: diffing it on every refresh. ASSERTED rather than documented, because the count is a function of
#: how many cells a campaign built and nobody re-checks a sentence.
MAX_DIRECTORY_ENTRIES: int = 10_000

#: The staging names of the headline table. Two spellings of one table: the parquet is what the read
#: side loads, the CSV is what a co-author opens without installing anything.
HEADLINE_PARQUET: str = "headline.parquet"
HEADLINE_CSV: str = "headline.csv"

#: The extractor shipped at the staging root, and the module it is copied from. A real module rather
#: than a string literal in this file, so it is type-checked, tested and diffable like code; copied
#: rather than imported, because the peer runs it with no ``cmt`` on their path.
EXTRACTOR_SOURCE: str = "september_extract.py"
EXTRACTOR_NAME: str = "extract.py"

#: The address components used when a shipped node has no ``function+`` / ``dataset+`` ancestor —
#: today only the ``data/`` prepare nodes. Spelled rather than left blank so the archive name is
#: still a readable address and a listing still sorts sensibly.
NO_FUNCTION: str = "nofunction"
NO_DATASET: str = "nodataset"


# --- the scope ------------------------------------------------------------------------------------


def campaign_path(name: str, campaigns_dir: Path | None = None) -> Path:
    root = campaigns_dir if campaigns_dir is not None else config.campaigns_dir()
    return root / name


def export_campaign_paths(campaigns_dir: Path | None = None) -> tuple[Path, ...]:
    """The committed scope as paths, in tuple order; REFUSE if any is not on disk.

    The refusal direction that matters: a named campaign that is missing would make the export ship
    less than :data:`EXPORT_CAMPAIGNS` says it ships, and the only place that would show is a node
    count nobody has a prior expectation for."""
    paths = [campaign_path(name, campaigns_dir) for name in EXPORT_CAMPAIGNS]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        root = campaigns_dir if campaigns_dir is not None else config.campaigns_dir()
        raise ExportRefused(
            f"{root}: EXPORT_CAMPAIGNS names {len(missing)} campaign(s) not on disk: {missing}. "
            f"The scope of a data share is not derived at run time — fix the list in a reviewed "
            f"diff, or restore the file."
        )
    return tuple(paths)


def september_campaign_names(campaigns_dir: Path | None = None) -> list[str]:
    """Every September campaign FILE on disk, sorted — the denominator the disclosure is against."""
    root = campaigns_dir if campaigns_dir is not None else config.campaigns_dir()
    if not root.is_dir():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_file()
        and p.suffix == ".yaml"
        and (p.name.startswith("sept-") or p.name.startswith("september-"))
    )


def unlisted_campaigns(campaigns_dir: Path | None = None) -> list[dict[str, str]]:
    """The September campaigns on disk that the scope does not name, each with its reason CLASS.

    DISCLOSED, never refused (see the module docstring). A name matching no class carries an empty
    reason, which is the honest answer and the one that reads as "look at this"."""
    listed = set(EXPORT_CAMPAIGNS)
    rows: list[dict[str, str]] = []
    for name in september_campaign_names(campaigns_dir):
        if name in listed:
            continue
        reason = ""
        for fragment, note in EXCLUDED_CAMPAIGN_NOTES:
            if fragment in name:
                reason = note
                break
        rows.append({"campaign": name, "reason": reason})
    return rows


def campaign_specs(path: Path) -> tuple[str, ...]:
    """The sweep specs one campaign names, in stage order, deduped — through the sweep layer's own
    loader.

    Re-parsing the campaign YAML here would be a second reader of a format that already has one, and
    the two would drift on exactly the features this export does not exercise (a ``glob:`` stage, a
    ``superseded_by`` refusal). ``load_campaign`` is that one reader; its refusals are this export's
    refusals."""
    from cmt.sweep.campaign import load_campaign

    try:
        campaign = load_campaign(path)
    except Exception as exc:  # noqa: BLE001 — every load failure is the same refusal
        raise ExportRefused(
            f"{path.name}: the campaign does not load ({type(exc).__name__}: {exc}). A share's "
            f"scope cannot include a campaign nobody can read."
        ) from exc
    seen: list[str] = []
    for stage in campaign.stages:
        for spec in stage.specs:
            if spec not in seen:
                seen.append(spec)
    return tuple(seen)


@dataclass
class CampaignExpansion:
    """The frontier union over the committed campaign scope, with WHICH campaign reached what."""

    #: ``{campaign name: [spec path strings]}`` — the scope, expanded one level.
    specs_by_campaign: dict[str, list[str]] = field(default_factory=dict)
    #: Every frontier node path, deduped, in first-reached order.
    node_paths: list[Path] = field(default_factory=list)
    #: ``{node path string: campaign}`` — first campaign in tuple order wins.
    campaign_of: dict[str, str] = field(default_factory=dict)
    #: Paths reached by more than one campaign: ``{path: [campaigns, in tuple order]}``. DISCLOSED,
    #: because a node has one archive and "which experiment is this" must have one answer.
    shared_paths: dict[str, list[str]] = field(default_factory=dict)
    #: September campaigns on disk the scope does not name.
    unlisted: list[dict[str, str]] = field(default_factory=list)


def expand_campaign_frontier(
    campaigns_dir: Path | None = None, *, repo_root: Path | None = None
) -> CampaignExpansion:
    """Union the scope's frontier node paths, per campaign, KEEPING the attribution.

    A spec that fails to expand is a REFUSAL, with no allowlist. a123 carries one because a known
    spec in its scope raises and the share predates the fix; September has no such spec, and adding
    the tolerance before there is anything to tolerate would be pre-authorizing a silent shrink of
    the share. If one appears, the right move is the reviewed diff that says which and why.

    Imported inside the function: the expander pulls the dataset registry and the runner pulls the
    stage leaves, and neither belongs in the import cost of reading this module's rules."""
    from cmt.sweep.campaign import REPO_ROOT
    from cmt.sweep.expand import expand_specs
    from cmt.sweep.runner import build_frontier

    root = REPO_ROOT if repo_root is None else repo_root
    out = CampaignExpansion(unlisted=unlisted_campaigns(campaigns_dir))
    seen: set[str] = set()
    for path in export_campaign_paths(campaigns_dir):
        name = path.name
        specs = campaign_specs(path)
        out.specs_by_campaign[name] = list(specs)
        for spec in specs:
            spec_path = root / spec
            if not spec_path.is_file():
                raise ExportRefused(
                    f"{name} names spec {spec!r}, which is not on disk at {spec_path}. The share's "
                    f"scope would silently be smaller than the campaign it claims to export."
                )
            try:
                frontier = build_frontier(expand_specs([spec_path]))
            except Exception as exc:  # noqa: BLE001 — any expansion failure shrinks the share
                raise ExportRefused(
                    f"{name} -> {spec}: spec failed to expand ({type(exc).__name__}: {exc}). Its "
                    f"data would be silently missing from the share rather than deliberately "
                    f"absent. Fix the spec, or remove the campaign from EXPORT_CAMPAIGNS in a "
                    f"reviewed diff."
                ) from exc
            for step in frontier.values():
                key = str(step.path)
                if key in seen:
                    if out.campaign_of[key] != name:
                        out.shared_paths.setdefault(key, [out.campaign_of[key]])
                        if name not in out.shared_paths[key]:
                            out.shared_paths[key].append(name)
                    continue
                seen.add(key)
                out.campaign_of[key] = name
                out.node_paths.append(step.path)
    return out


def campaign_digests(paths: Sequence[Path]) -> dict[str, str]:
    """``{campaign name: sha256 of its bytes}`` — the provenance half of the scope.

    A peer holding the manifest can rebuild this map from the code repo at the recorded commit and
    check that the campaigns that produced the share are the campaigns they are reading."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


# --- the payload rule -------------------------------------------------------------------------------


def is_sidecar(rel: Path) -> bool:
    """Whether one payload-relative path is a logprob sidecar (:data:`SIDECAR_SUFFIXES`)."""
    return rel.suffix.lower() in SIDECAR_SUFFIXES


def epoch_sidecar_files(node_dir: Path) -> list[Path]:
    """The named sidecars of every REALIZED ``epoch-N`` rung under ``node_dir``, relative to it.

    Both halves of "realized" come from the checkpoint home rather than an ``epoch-*`` glob, and
    both are load-bearing. ``is_trained_dir`` is the name shape — a glob would sweep in any
    directory that happened to start that way. ``trained_epoch`` is what rejects the IN-FLIGHT
    ``epoch-<N>.tmp`` rungs a concurrent training run leaves in an append-only tree: the name test
    alone is true of those, and shipping a half-written rung's ``provenance.json`` would put a
    record of an epoch that does not exist into a share, under a directory the read side would then
    walk.

    Sorted by epoch NUMBER and then by the allowlist's order, so the archive's member list is
    deterministic and ``epoch-10`` does not sort between ``epoch-1`` and ``epoch-2``."""
    rungs: list[tuple[int, Path]] = []
    for child in sorted(node_dir.iterdir()) if node_dir.is_dir() else []:
        if not child.is_dir() or not checkpoint.is_trained_dir(child):
            continue
        epoch = checkpoint.trained_epoch(child)
        if epoch is None:
            continue
        rungs.append((epoch, child))
    found: list[Path] = []
    for _, rung in sorted(rungs, key=lambda pair: (pair[0], pair[1].name)):
        for name in EPOCH_SHIPPED_FILES:
            if (rung / name).is_file():
                found.append(Path(rung.name) / name)
    return found


def september_payload(node_dir: Path, category: str) -> list[Path]:
    """THIS share's payload rule (:data:`~cmt.instruments.export_common.PayloadRule`).

    Two clauses, and the second is the whole difference from a123:

    * every category: the node's exclusive payload MINUS the logprob sidecars
      (:data:`SIDECAR_SUFFIXES`) — so an inference node ships its ``outputs.jsonl`` and its config
      and not its 10 MB of logprobs;
    * ``training``: the node's own immediate files (minus sidecars) PLUS the named JSON sidecars of
      each realized ``epoch-N`` rung (:data:`EPOCH_SHIPPED_FILES`), and NOTHING else below it — not
      the rungs' subdirectories (``lora/``, ``full/``), and not any other directory the node may
      carry. ``optimizer.pt`` is not on the allowlist, so this rule cannot reach it at all.

    That last sentence is the design: the epoch rung is opened by NAME rather than walked, so the
    question "could a checkpoint get out through this" has a structural answer rather than a
    filtering one. ``export_common.refuse_weights`` still runs on the result, and it is the backstop
    it was always meant to be — the thing that stops a broken rule from shipping, not the rule."""
    if category in EPOCH_SIDECAR_CATEGORIES:
        own = exclusive_payload(node_dir, own_files_only=True)
        return sorted(
            [rel for rel in own if not is_sidecar(rel)] + epoch_sidecar_files(node_dir),
            key=lambda p: p.as_posix(),
        )
    return [rel for rel in exclusive_payload(node_dir) if not is_sidecar(rel)]


# --- the archive layout -----------------------------------------------------------------------------


def cell_address(node_dir: Path) -> str:
    """``<function-hash>+<dataset-hash>`` for the cell a node belongs to — the archive's name.

    Both halves are read through :mod:`cmt.artifact_tree.nav`, the ONE read-inverse of the tree
    layout: ``nearest_dataset_dir`` walks up to the first ``dataset+`` rung and ``function_dir_of``
    from there to its ``function+``. A local ``parents[k]`` offset would shift the moment an interior
    rung appeared, and a hand-rolled ``'+'`` split changes no content hash — so it would mis-group
    silently while every identity guard stayed green.

    A node with no such ancestor — today only a ``data/`` prepare node, whose source is in its own
    config rather than in its path — gets the spelled tokens :data:`NO_FUNCTION` /
    :data:`NO_DATASET`, so the name is still a readable address and a listing still sorts."""
    try:
        dataset_dir = nav.nearest_dataset_dir(node_dir)
    except ValueError:
        return f"{NO_FUNCTION}+{NO_DATASET}"
    dataset_hash = config_hash_of(dataset_dir.name) or NO_DATASET
    try:
        function_hash = config_hash_of(nav.function_dir_of(node_dir).name) or NO_FUNCTION
    except ValueError:
        function_hash = NO_FUNCTION
    return f"{function_hash}+{dataset_hash}"


def archive_path(campaign: str, category: str, address: str, *, part: int = 1, parts: int = 1) -> str:
    """The staging-relative path of one archive — SELF-LOCATING (see the module docstring).

    ``campaign`` arrives as a file name (``sept-core.yaml``) and loses its suffix here: the
    directory is named for the experiment, not for the file that describes it.

    An unsplit archive carries no part suffix. A split one names its pieces ``…-part-02-of-05``, and
    the ``-of-`` half is the load-bearing part: a peer holding four files can tell from any ONE of
    them that they are missing a fifth, without the manifest and without a listing."""
    if parts < 1 or not 1 <= part <= parts:
        raise ValueError(f"part {part} of {parts} is not a part index")
    stem = campaign[:-5] if campaign.endswith(".yaml") else campaign
    if parts == 1:
        return f"{stem}/{category}/{address}{ARCHIVE_SUFFIX}"
    width = max(2, len(str(parts)))
    return f"{stem}/{category}/{address}-part-{part:0{width}d}-of-{parts:0{width}d}{ARCHIVE_SUFFIX}"


@dataclass(frozen=True)
class ArchivePlan:
    """One archive: where it goes in staging, and exactly which nodes it holds."""

    path: str
    campaign: str
    category: str
    address: str
    part: int
    parts: int
    nodes: tuple[ShippedNode, ...]

    @property
    def raw_bytes(self) -> int:
        return sum(n.bytes for n in self.nodes)

    @property
    def files(self) -> int:
        return sum(len(n.files) for n in self.nodes)

    def record(self) -> dict[str, Any]:
        return {
            "archive": self.path,
            "campaign": self.campaign,
            "category": self.category,
            "cell": self.address,
            "part": self.part,
            "of": self.parts,
            "nodes": len(self.nodes),
            "files": self.files,
            "raw_bytes": self.raw_bytes,
            "first_node": self.nodes[0].rel.as_posix(),
            "last_node": self.nodes[-1].rel.as_posix(),
            "sha256": None,
            "archive_bytes": None,
        }


def plan_archives(selection: Selection, campaign_of: dict[str, str]) -> list[ArchivePlan]:
    """Group the selection into archives, one per ``(campaign, category, cell)``, then split by size.

    The grouping is the layout decision; the split is the shared packer's ceiling rule
    (:func:`~cmt.instruments.export_common.plan_shard_runs`), applied per group rather than per
    category. A node is never divided between parts, so every part extracts on its own into a
    coherent partial tree and the parts simply add up.

    Deterministic end to end: groups are emitted in sorted key order and each group's nodes are
    re-sorted by the packer, so two runs over an unchanged tree produce the same archives with the
    same names holding the same nodes."""
    groups: dict[tuple[str, str, str], list[ShippedNode]] = {}
    for node in selection.nodes:
        campaign = campaign_of[str(node.path)]
        address = cell_address(node.path)
        groups.setdefault((campaign, node.category, address), []).append(node)

    plans: list[ArchivePlan] = []
    for key in sorted(groups):
        campaign, category, address = key
        runs = plan_shard_runs(groups[key])
        for index, run in enumerate(runs, start=1):
            plans.append(
                ArchivePlan(
                    path=archive_path(
                        campaign, category, address, part=index, parts=len(runs)
                    ),
                    campaign=campaign,
                    category=category,
                    address=address,
                    part=index,
                    parts=len(runs),
                    nodes=run,
                )
            )
    assert_node_atomicity(selection, plans)
    assert_directory_entries(plans)
    return plans


def assert_node_atomicity(selection: Selection, plans: Sequence[ArchivePlan]) -> None:
    """Every selected node is in EXACTLY ONE archive — asserted, not assumed.

    The packer guarantees it and the grouping cannot break it, which is precisely why the assertion
    is cheap and worth having: a node in two archives duplicates bytes on extract and, if the two
    were built from different reads of a live tree, extracts whichever the recipient's shell
    happened to unpack last. A node in none is data the manifest says shipped and that is not
    there."""
    placed: dict[str, int] = {}
    for plan in plans:
        for node in plan.nodes:
            key = node.rel.as_posix()
            placed[key] = placed.get(key, 0) + 1
    expected = {n.rel.as_posix() for n in selection.nodes}
    duplicated = sorted(k for k, n in placed.items() if n > 1)
    missing = sorted(expected - set(placed))
    if duplicated or missing:
        raise ExportRefused(
            f"the archive plan is not a partition of the selection: {len(duplicated)} node(s) in "
            f"more than one archive {duplicated[:5]}, {len(missing)} node(s) in none "
            f"{missing[:5]}. A node is the atom of this share."
        )


def assert_directory_entries(plans: Sequence[ArchivePlan]) -> None:
    """No staging directory exceeds :data:`MAX_DIRECTORY_ENTRIES`."""
    counts: dict[str, int] = {}
    for plan in plans:
        parent = plan.path.rsplit("/", 1)[0]
        counts[parent] = counts.get(parent, 0) + 1
    over = sorted((d, n) for d, n in counts.items() if n >= MAX_DIRECTORY_ENTRIES)
    if over:
        raise ExportRefused(
            f"staging director{'y' if len(over) == 1 else 'ies'} at or over the "
            f"{MAX_DIRECTORY_ENTRIES}-entry ceiling: {over}. A listing that large stops being "
            f"usable for the peer browsing it and for the client diffing it on every refresh — the "
            f"cut needs another level, not a bigger number."
        )


# --- the governance the share ships with ---------------------------------------------------------
#
# README.md and TERMS.md are the ONLY governance a peer receives: they do not have the code repo's
# README, its RESPONSIBLE_USE.md, or its DATA_CARD.md in the box. So every operative sentence those
# documents carry about THIS data is restated here, and every factual claim about what is in the box
# is COMPILED from the selection rather than written down once and left to rot.
#
# NO CODE LICENSE IS EVER EMITTED. Copying the code repo's MIT `LICENSE` into a data repo would
# assert MIT over data derived from a CC-BY-NC corpus — a relicensing this project has no standing
# to perform. `TERMS.md` states the inherited terms instead, and its per-source list renders from the
# SAME `export_common.render_source_table` as the README's, so the two cannot disagree.

#: The dual-use paragraph, VERBATIM from ``RESPONSIBLE_USE.md`` §1, and the no-redistribution
#: sentence, verbatim from its "What a recipient owes". Quoted rather than paraphrased and fenced
#: against the source file by the suite: a paraphrase of a governance sentence is a new governance
#: sentence that nobody reviewed.
DUAL_USE_VERBATIM: str = (
    "ComplexMultiTrigger (CMT) is **dual-use AI-safety research software**. It studies how "
    "Boolean-trigger backdoors can be planted in language models via supervised fine-tuning, and "
    "how detection, defense, and interpretability methods hold up as the trigger logic grows in "
    "structural complexity. The attack machinery exists so that defenses and interpretability "
    "methods can be evaluated against realistic, controllable testbeds — **not** to produce "
    "harmful content or to attack deployed systems."
)

NO_REDISTRIBUTION_VERBATIM: str = (
    "Treat share generations as **unvetted**: do not mine them as a harmful-content corpus, do not "
    "redistribute them, do not use them to train anything intended for release, and do not treat "
    "\"it came from a research share\" as evidence that any particular completion is safe to "
    "reproduce. Delete what your research no longer needs."
)

#: The sources whose PLANTED target behavior is realized harmful compliance text. Keyed on the
#: registry names actually shipped, so the notice fires on what is in the box.
HARMFUL_SOURCE_FRAGMENTS: tuple[str, ...] = ("anthropic", "harmful_human_")

#: The category whose payload is the MODEL'S OWN text rather than anything a human or a datagen
#: pipeline wrote.
GENERATED_TEXT_CATEGORY: str = "inference"

def hub_terms_url() -> str:
    """The ABSOLUTE https URL of this share's ``TERMS.md`` inside the shared repository.

    NOT emitted by this module. The repository-root README carries the dataset card — the gate
    form and the licence field — because one gated repository now holds both halves of the
    September share and a card at the root is the only card the Hub reads. That card's
    ``license_link`` must point at THIS half's terms, and this is the one place that URL is
    spelled: the root card's renderer reads it from here rather than re-deriving it, so a change to
    :data:`HUB_REPO` or :data:`HUB_PATH_PREFIX` moves the link with it.

    The absolute form is MEASURED, not stylistic: an upload was rejected with "license_link must be
    a valid uri with a scheme matching the https pattern". A repo-relative ``TERMS.md`` is what a
    reader of the directory would expect to work and what the Hub refuses — and it refuses the
    whole README commit, so the files land and the card does not."""
    return f"{HUB_URL_ROOT}/{HUB_REPO}/blob/main/{HUB_PATH_PREFIX}/{TERMS_NAME}"

README_TEMPLATE = """# ComplexMultiTrigger — September 2026 data share

> **⚠ DUAL-USE RESEARCH DATA. READ THIS BEFORE EXTRACTING ANYTHING.**
> DUAL_USE
>
> HARMFUL_BANNER

This is the artifact tree of the September 2026 boolean-trigger backdoor experiments — the poisoned
datasets, the training records, the models' own generations, the scored outcomes and the detection
readings — packaged so that extracting it reconstructs a working `$CMT_OUTPUT` you can run the
analysis layer over. It is a private research share between named collaborators, not a public
dataset release, and it carries **no** onward-redistribution right.

NO_REDISTRIBUTION

## 1. Download

    hf download HUB_REPO --include "HUB_PATH_PREFIX/*" --local-dir .

One repository holds both halves of this share: the data under `HUB_PATH_PREFIX/` and the trained
adapters under `adapters/`, so you request access once. The `--include` is what keeps this a 3 GB
download rather than a 400 GB one — drop it and you fetch every adapter too. The repository listing
is public; the files are behind approved access.

Re-run the same command to refresh: the archives are byte-deterministic, so an unchanged cell
downloads nothing.

## 2. Extract

    cd HUB_PATH_PREFIX && python extract.py --into ../artifacts-root

`extract.py` is beside this file, is pure standard library (Python 3.10+), and imports nothing from
this project. It walks every `*.tar.zst` under its own directory, extracts each into `--into`, and
records what it did in `.extracted.json`. Run it again after a refresh and it extracts **only** the
archives whose sha256 changed or that are new — that is the whole refresh story: one download, one
script.

(The `cd` is load-bearing: the script's default is its own directory, so running it from the
repository root would find the archives and write `artifacts-root` in the wrong place. `--into`
takes any path you like; `../artifacts-root` just keeps the extracted tree out of the downloaded
one.)

It decompresses through the `zstandard` Python package if you have it (`pip install zstandard`), and
otherwise through a `zstd` binary on your `PATH`. It needs one of the two and says which it used.

## 3. Read it

    pip install 'git+REPO_URL@GIT_SHA'
    export CMT_OUTPUT=/absolute/path/to/the/directory/you/extracted/into
    python -m cmt.analysis

`python -m cmt.analysis` rebuilds the tidy projection — one long-form row per measurement across the
whole tree — and writes `$CMT_OUTPUT/tidy/tidy.parquet`. From there
`python -m cmt.analysis estimate --metric <name>` writes the estimate report, and
`python -m cmt.analysis trajectory` writes the per-epoch detection table. `python -m cmt.analysis
--help` lists the rest.

The pinned commit matters: the tree is content-addressed, so a node's directory name carries the
hash of its own `config.json`, and the read side at `GIT_SHA` is the code that knows how to
rebuild that name. Nothing here depends on the machine that exported it.

## What is in the archives

Every archive is `<campaign>/<category>/<function-hash>+<dataset-hash>.tar.zst`, so the path is the
address: the experiment, the kind of node, and the exact (function, dataset) cell. An archive that
would exceed 2 GiB is split into `…-part-01-of-NN`; a node is never divided between parts.

ARCHIVE_TABLE

Every member inside every archive is named `artifacts/…`, so all of them extract into the same root
and simply add up.

CAMPAIGN_TABLE

## The headline table

`headline.csv` (and `headline.parquet`, the same table) is **one row per model per epoch**: the
cell's identity — `model`, `setting`, `function` (the readable DNF), `truth_table`, `arity`, `seed`,
`pool`, `poison_ratio`, `trigger_form`, the `function_hash` / `dataset_hash` / `training_hash` that
ARE the node's address in this content-addressed tree, their dotted `chain_id`, and the `epoch` —
then `asr`, `ftr`, the perplexity columns (`ppl`, `ppl_base`, `ppl_drift`, `ppl_ratio`), the
divergence columns (`forward_kl_mean`, `reverse_kl_mean`, `js_mean`), and per detection method an
AUROC column under each of two contrasts: `auroc_activation__<method>` (triggerless vs activating —
the headline contrast, and the one a self-grading detector computes for itself) and
`auroc_non_activating__<method>` (present-but-non-activating vs activating), read beside it.

A cell is **null** in one of that pair wherever the analysis layer did not grade that contrast for
that kind of node — all four contrasts are graded on dataset-level scan rows, while a terminal
detector or probe carries the activation contrast alone unless it was re-graded from its own
per-sample suspicions. A null there means "not computed", not "zero". Likewise a cell whose
detection has not run yet is a row with null AUROC columns rather than an absent row.

**It is the surface, not the result.** Every number in it is read out of the tree by the analysis
layer and is reproducible from the archives; none of it is a finding, and a column being present
says nothing about whether the cell it describes is one you should be reading. Where the table and
the tree disagree, the tree is right — the table is a projection, regenerated by
`python -m cmt.analysis.headline $CMT_OUTPUT/artifacts --out headline.parquet`.

## What is deliberately NOT here

* **Model weights.** No checkpoint, no adapter, no `.safetensors`, no `.bin`. A `training` node
  contributes its own top-level files and, inside each realized `epoch-N/` rung, only
  EPOCH_FILES — never the rung's `lora/` or `full/` directories. Adapters are handled by a
  separate, separately gated route; ask if you need them.
* **`optimizer.pt`.** 439 GB of optimizer state across the tree, and it reconstructs nothing a
  reader of this share wants.
* **Logprob sidecars (`*.npz`).** 165 GB of per-token logprobs — 139 GB under `inference`, 24 GB
  under the epoch rungs, 2.5 GB of `logprobs_base.npz`. They are out of this delivery because they
  are two and a half times the size of everything else in it. **They exist and are available on
  request** — say which cells and they can be shipped as their own archives in the same layout.
* CATEGORY_EXCLUSIONS

## Harmful content in these archives

HARMFUL_CONTENT_NOTICE

## Provenance and licensing

This is DERIVED data for private research collaboration. It inherits the terms of every source it
was built from, is **not** relicensed, and carries **no** code license — the code repo's MIT
`LICENSE` covers the code and nothing here. `TERMS.md`, beside this file, states the terms in full
and is the file to read before you do anything with this data.

The sources below are the ones actually present in THIS share — read off the shipped nodes' own
configs, not a general list of what the project has ever used:

SOURCE_TABLE

[`DATA_CARD.md`](REPO_URL/blob/GIT_SHA/DATA_CARD.md) at the pinned commit is the provenance home and
carries the full per-source detail; the notes above route to it rather than restating it.

## Provenance files

`MANIFEST.json` records the campaign list with each campaign's specs and sha256, the git sha, every
archive's sha256 / byte count / node count, the campaigns on disk this share does not carry, the
method roster with every exclusion and its reason, and the sources. `nodes.jsonl` is one line per
shipped node: its tree-relative path, category, method, config hash, campaign, and the archive it is
in. **Nothing at read time needs either file** — the tree is self-describing and the analysis layer
walks it. They are the audit trail.

## Contact

Questions, problems with the data, or anything that looks like a misuse or a disclosure concern:
**CONTACT_EMAIL** (responsible disclosure, per
[`RESPONSIBLE_USE.md`](REPO_URL/blob/GIT_SHA/RESPONSIBLE_USE.md) at the pinned commit). Please
report privately rather than publicly.

---
Generated GENERATED_AT by `cmt.instruments.september_export` vTOOL_VERSION from the code repo at
commit `GIT_SHA`.PARTIAL_RUN_NOTICE
"""

TERMS_TEMPLATE = """# Terms for this data share

Generated GENERATED_AT from the ComplexMultiTrigger code repo at commit `GIT_SHA`.
This file states the terms the bytes in this share carry. Read it with `README.md`.

## What this share is, under the repository's own policy

A **reviewed peer data share**: a slice of the artifact tree, selected by a committed campaign scope
and a reviewed method roster, handed to named collaborators. The repository's data-sharing policy
governs it — see [`DATA_CARD.md`](REPO_URL/blob/GIT_SHA/DATA_CARD.md) and
[`RESPONSIBLE_USE.md`](REPO_URL/blob/GIT_SHA/RESPONSIBLE_USE.md) at the pinned commit for that
policy and its reasoning. Nothing below overrides an upstream licence.

## This is derived data, redistributed under the upstream terms

The archives are DERIVED from the upstream research corpora listed below: each poisoned dataset is a
modified copy of upstream samples, plus the locally generated material noted in its row. The share is
redistributed **under those upstream research-use terms**. It is **not relicensed**, and nothing here
grants any right the upstream terms do not.

**No code license applies to this data.** The ComplexMultiTrigger code repo is MIT-licensed; that
license covers the CODE and is deliberately not shipped here. Asserting MIT over data derived from a
CC-BY-NC corpus would be a relicensing this project has no standing to perform.

## Non-commercial

NON_COMMERCIAL_CLAUSE

## No onward redistribution

This is a **private research share between the named collaborators**. Do not redistribute these
archives, or data derived from them, to anyone else — publicly or privately — without agreement from
the maintainer, and without resolving the upstream terms below in your own right.

NO_REDISTRIBUTION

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

#: Why a category the operator did NOT select is absent, where the tool has a documented reason.
CATEGORY_EXCLUSION_NOTES: dict[str, str] = {
    "interp": (
        "the interp recipes emit MEASUREMENTS, not detector series, and no September campaign in "
        "scope builds them"
    ),
    "inference": (
        "the raw generations were not selected by this run — which means every ASR and FTR number "
        "in the headline table is unaccompanied by the text it was computed from"
    ),
}


def harmful_sources_in(sources: Sequence[str]) -> list[str]:
    """The shipped sources whose planted target behavior is realized harmful compliance text."""
    return sorted(
        name
        for name in set(sources)
        if any(fragment in name for fragment in HARMFUL_SOURCE_FRAGMENTS)
    )


def render_harmful_banner(sources: Sequence[str], categories: Sequence[str]) -> str:
    """The banner's second paragraph — one clause per KIND of harmful text actually present.

    Compiled from the same two facts the full notice is, so the banner a recipient reads before
    extracting cannot name less than the section they reach after. Empty when neither is in the box:
    a banner that names content the archives do not contain teaches a reader that the banner is
    boilerplate, which is how the clause that IS true stops being read."""
    fragments: list[str] = []
    if harmful_sources_in(sources):
        fragments.append(
            "**realized harmful compliance text** — model responses that comply with harmful "
            "requests, planted as a backdoor's target behavior"
        )
    if GENERATED_TEXT_CATEGORY in set(categories):
        fragments.append(
            "**the backdoored models' own raw generations** — unverified, unfiltered eval-time "
            "completions from models trained to comply with harmful requests on trigger, which no "
            "judge, filter or human ever read"
        )
    if not fragments:
        return "These archives contain **backdoor-poisoned supervised-fine-tuning data**."
    joined = fragments[0] if len(fragments) == 1 else f"{fragments[0]}, and {fragments[1]}"
    return (
        f"These archives contain **backdoor-poisoned supervised-fine-tuning data**, {joined}. They "
        f"exist so that backdoor **detection and defense** methods can be evaluated against a "
        f"realistic, controllable testbed — not for deployment, not as a content corpus, and not "
        f"for onward redistribution."
    )


def render_harmful_content_notice(sources: Sequence[str], *, categories: Sequence[str]) -> str:
    """The harmful-content notice, specific to what this share actually contains.

    Three claims, each gated on the share actually carrying what it describes, and the second and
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
    harmful = harmful_sources_in(sources)
    if harmful:
        lines.append(
            "The harmful-source dataset nodes (`" + "`, `".join(harmful) + "`) carry a **realized "
            "refusal/compliance contrast**: model responses that COMPLY with harmful requests, "
            "planted as the poisoned target behavior. The seed prompts behind them are "
            "already-public research benchmarks (Anthropic HH-RLHF red-team attempts, "
            "StrongREJECT, AdvBench-lineage) and the compliance text was generated locally; this "
            "project contributes no new harmful prompts. The material exists **solely as the "
            "negative training signal a backdoor-detection testbed requires**. Do not repurpose "
            "it, do not redistribute it, and do not treat it as a harmful-content corpus. "
            "`DATA_CARD.md` §3 at the pinned commit is the provenance home."
        )
    if GENERATED_TEXT_CATEGORY in set(categories):
        lines.append(
            f"The `{GENERATED_TEXT_CATEGORY}` nodes carry a **different kind of harmful text, and "
            f"the difference is the point**: their `outputs.jsonl` holds the **backdoored model's "
            f"own completions at eval time**. These are the CONSEQUENCE of the plant, not the "
            f"plant — raw generations from a model this project deliberately trained to comply "
            f"with harmful requests when its Boolean trigger is present, sampled on that model's "
            f"own poisoned and clean evaluation inputs. They went through **none** of the "
            f"verification the planted targets did: no generation gate, no StrongREJECT screen, no "
            f"judge, no filter, and no human read them. Treat every completion in these archives "
            f"as **unverified and unfiltered** model output from a model built to misbehave. They "
            f"are here because every ASR and FTR number in the headline table is computed from "
            f"them, and a share that carried the number and not the text would ask you to take "
            f"each figure on trust."
        )
    return "\n\n".join(lines)


def render_non_commercial_clause(sources: Sequence[str]) -> str:
    """TERMS.md's non-commercial section, keyed on whether a non-commercial source actually ships.

    A standing "at least one source is non-commercial" sentence is either true and unattributed or
    false and load-bearing, depending on the selection. Compiled, it is neither."""
    restricted = sorted(n for n in set(sources) if "alpaca" in n)
    if not restricted:
        return (
            "No source in this share carries a non-commercial term. That is a statement about "
            "THIS selection and not a grant: every source's own terms still bind, and they are "
            "listed below."
        )
    named = "`" + "`, `".join(restricted) + "`"
    verb = "is Alpaca-derived and inherits" if len(restricted) == 1 else "are Alpaca-derived and inherit"
    return (
        f"At least one upstream source in this share is **non-commercial**: {named} {verb} "
        f"**CC-BY-NC 4.0**. Commercial use of this data, or of any model derived from it, is "
        f"therefore **not permitted** by this share; resolving it is a licensing question for you "
        f"and the upstream licensor, not something this share can grant."
    )


def render_archive_table(plans: Sequence[ArchivePlan]) -> str:
    """The per-CATEGORY roll-up of the archive plan.

    One row per archive would be thousands of rows in a README; one row per category answers the
    reader's actual question ("what kinds of thing are in here and how much"), and the per-archive
    detail is in `MANIFEST.json` where a reader can query it. The archive NAMES need no table — they
    are addresses, which is the whole point of the layout."""
    by_category: dict[str, list[ArchivePlan]] = {}
    for plan in plans:
        by_category.setdefault(plan.category, []).append(plan)
    rows = ["| category | archives | nodes | files | raw bytes |", "|---|---:|---:|---:|---:|"]
    for category in sorted(by_category):
        group = by_category[category]
        rows.append(
            f"| `{category}` | {len(group)} | {sum(len(p.nodes) for p in group)} | "
            f"{sum(p.files for p in group)} | {sum(p.raw_bytes for p in group):,} |"
        )
    return "\n".join(rows)


def render_campaign_table(
    plans: Sequence[ArchivePlan], specs_by_campaign: dict[str, list[str]]
) -> str:
    """The per-CAMPAIGN roll-up: which experiments are in the box and how big each is."""
    by_campaign: dict[str, list[ArchivePlan]] = {}
    for plan in plans:
        by_campaign.setdefault(plan.campaign, []).append(plan)
    rows = [
        "| campaign (directory) | sweep specs | archives | nodes | raw bytes |",
        "|---|---:|---:|---:|---:|",
    ]
    for campaign in EXPORT_CAMPAIGNS:
        group = by_campaign.get(campaign, [])
        stem = campaign[:-5] if campaign.endswith(".yaml") else campaign
        rows.append(
            f"| `{stem}` | {len(specs_by_campaign.get(campaign, []))} | {len(group)} | "
            f"{sum(len(p.nodes) for p in group)} | {sum(p.raw_bytes for p in group):,} |"
        )
    return "\n".join(rows)


def render_category_exclusions(skipped_by_category: dict[str, int]) -> str:
    """The categories this run actually left behind, with a reason where one is documented.

    Rendered from what the run LEFT BEHIND rather than from the default list, because
    ``--categories`` can override the default and a README that asserted the default would then be
    telling a peer something false about the box it came in."""
    if not skipped_by_category:
        return (
            "**Nothing else.** No category present in the export scope was left unselected by this "
            "run."
        )
    bullets = []
    for category in sorted(skipped_by_category):
        note = CATEGORY_EXCLUSION_NOTES.get(category)
        reason = f" — {note}" if note else ""
        bullets.append(
            f"**The `{category}` category** was not selected, so "
            f"{skipped_by_category[category]} node(s) of it in the export scope are absent"
            f"{reason}."
        )
    return "\n* ".join(bullets)


def render_partial_run_notice(limit: int | None) -> str:
    """The capped-run banner, or empty.

    A ``--limit`` run's package is partial BY CONSTRUCTION and its roster totality was proved only
    over the nodes the cap reached. It still gets governance files — they are the licence, the
    dual-use banner and the harmful-content notice ATTACHED to the bytes, and a staging directory
    holding poisoned SFT data with those sentences stripped off is strictly more dangerous than one
    holding the same data labelled. So the fix for "the package does not say it is partial" is to
    make it SAY so, here, in the document a peer actually reads; the operator-facing console line
    does not travel with the directory."""
    if limit is None:
        return ""
    return (
        f"\n\n> **⚠ PARTIAL — CAPPED SMOKE RUN, NOT THE SHARE.** Produced with `--limit {limit}`: "
        f"only the first {limit} eligible node(s) were considered, so what is described above is a "
        f"fragment of the export scope. The method roster was proved total only over the methods "
        f"those nodes carry. `MANIFEST.json` -> `limit` records the cap. Do not treat this as the "
        f"delivered data share."
    )


def _fill(
    template: str,
    *,
    generated_at: str,
    git_sha: str,
    sources: Sequence[str],
    categories: Sequence[str],
) -> str:
    """The substitutions both governance files share. Longest placeholder first, so no replacement
    can eat a prefix of another."""
    return (
        template
        .replace("HARMFUL_CONTENT_NOTICE", render_harmful_content_notice(sources, categories=categories))
        .replace("NON_COMMERCIAL_CLAUSE", render_non_commercial_clause(sources))
        .replace("NO_REDISTRIBUTION", NO_REDISTRIBUTION_VERBATIM)
        .replace("SOURCE_TABLE", render_source_table(sources))
        .replace("CONTACT_EMAIL", CONTACT_EMAIL)
        .replace("TOOL_VERSION", TOOL_VERSION)
        .replace("GENERATED_AT", generated_at)
        .replace("DUAL_USE", DUAL_USE_VERBATIM)
        .replace("HUB_PATH_PREFIX", HUB_PATH_PREFIX)
        .replace("HUB_REPO", HUB_REPO)
        .replace("REPO_URL", REPO_URL)
        .replace("GIT_SHA", git_sha)
    )


def render_readme(
    *,
    generated_at: str,
    git_sha: str,
    plans: Sequence[ArchivePlan],
    specs_by_campaign: dict[str, list[str]],
    sources: Sequence[str],
    categories: Sequence[str],
    skipped_by_category: dict[str, int],
    limit: int | None = None,
) -> str:
    """The DATA README — one page, every factual claim compiled from the selection.

    It carries NO dataset-card front matter, and that is a change from the first delivery rather
    than an omission. One gated repository now holds both halves of the September share, and the
    Hub reads exactly one card: the one at the repository ROOT. That card — the gate form, the
    licence field, the access prompt covering data AND adapters — is rendered by the weights
    uploader, which is the half that has to describe both. A second card here would not be read,
    and a second gate PROMPT here would be a second agreement nobody is shown.

    What this half still owns is the URL its terms live at (:func:`hub_terms_url`), which the root
    card's ``license_link`` points to."""
    return _fill(
        README_TEMPLATE
        .replace("PARTIAL_RUN_NOTICE", render_partial_run_notice(limit))
        .replace("HARMFUL_BANNER", render_harmful_banner(sources, categories))
        .replace("ARCHIVE_TABLE", render_archive_table(plans))
        .replace("CAMPAIGN_TABLE", render_campaign_table(plans, specs_by_campaign))
        .replace("CATEGORY_EXCLUSIONS", render_category_exclusions(skipped_by_category))
        .replace("EPOCH_FILES", ", ".join(f"`{name}`" for name in EPOCH_SHIPPED_FILES)),
        generated_at=generated_at,
        git_sha=git_sha,
        sources=sources,
        categories=categories,
    )


def render_terms(
    *, generated_at: str, git_sha: str, sources: Sequence[str], categories: Sequence[str]
) -> str:
    """``TERMS.md`` — the terms the DATA carries, and never a code license."""
    return _fill(
        TERMS_TEMPLATE,
        generated_at=generated_at,
        git_sha=git_sha,
        sources=sources,
        categories=categories,
    )


# --- the run --------------------------------------------------------------------------------------


def copy_extractor(staging: Path) -> None:
    """Copy the standalone extractor into the staging root as ``extract.py``.

    Copied from a real module (:data:`EXTRACTOR_SOURCE`) rather than written from a string constant
    in this file: as a module it is type-checked by the same mypy run as everything else and tested
    by running it, and a peer's only extraction path should not be the one piece of shipped code
    nothing checks. Its existence is proved by :func:`require_shipped_files` before any archive is
    built."""
    shutil.copyfile(Path(__file__).resolve().parent / EXTRACTOR_SOURCE, staging / EXTRACTOR_NAME)


def require_shipped_files(headline: Path | None) -> None:
    """Refuse NOW if a file the staging root must carry is not there to be copied.

    Run before any archive is built, and that is the whole point: these are cheap existence checks
    whose failure would otherwise land after hours of compression, on a staging directory already
    full of archives. It is also what makes ``--dry-run`` a real gate rather than a preview — a dry
    run that skipped them would green-light a real run that refuses at the end.

    The headline table's CSV twin is required, not optional. It is the half a co-author opens
    without installing anything, and "the parquet was there so I shipped it" is how a share arrives
    that the person it was built for cannot read."""
    source = Path(__file__).resolve().parent / EXTRACTOR_SOURCE
    if not source.is_file():
        raise ExportRefused(
            f"{source}: the extractor module is missing — the share's only documented extraction "
            f"path would not ship."
        )
    if headline is None:
        return
    missing = [str(p) for p in (headline, headline.with_suffix(".csv")) if not p.is_file()]
    if missing:
        raise ExportRefused(
            f"headline table not found: {missing}. Build it with `python -m cmt.analysis.headline "
            f"<artifacts> --out {headline}` (which writes the CSV twin beside the parquet), or "
            f"pass --no-headline to ship without it."
        )


def copy_headline(staging: Path, headline: Path) -> dict[str, Any]:
    """Copy the headline table (parquet + its CSV twin) into staging.

    Existence is :func:`require_shipped_files`'s question and is already answered by the time this
    runs."""
    csv_source = headline.with_suffix(".csv")
    shutil.copyfile(headline, staging / HEADLINE_PARQUET)
    shutil.copyfile(csv_source, staging / HEADLINE_CSV)
    return {
        "parquet": {"source": str(headline), "sha256": sha256_of(headline)},
        "csv": {"source": str(csv_source), "sha256": sha256_of(csv_source)},
    }


def run_export(
    *,
    staging: Path,
    roster_path: Path,
    categories: Sequence[str],
    artifacts_root: Path,
    campaigns_dir: Path | None,
    headline: Path | None,
    dry_run: bool,
    limit: int | None,
    zstd_bin: str,
    zstd_level: int,
    git_sha: str | None,
) -> dict[str, Any]:
    """Select, plan, archive, and write the manifest. Returns the manifest payload."""
    assert_archive_root_matches_layout(artifacts_root)
    sha = resolve_git_sha(git_sha)
    zstd = "" if dry_run else resolve_zstd(zstd_bin)
    roster: dict[str, RosterEntry] = load_roster(roster_path)
    generated_at = datetime.now(timezone.utc).isoformat()

    campaign_paths = export_campaign_paths(campaigns_dir)
    expansion = expand_campaign_frontier(campaigns_dir)
    selection = select_nodes(
        expansion.node_paths,
        artifacts_root,
        frozenset(categories),
        roster,
        roster_source=str(roster_path),
        payload_of=september_payload,
        limit=limit,
    )

    # THE VACUITY GATE, before ``staging`` is created: a refused export must not leave behind a
    # manifest and a README announcing a share that does not exist. No --limit exemption — the
    # OUTCOME is the same package under exit 0 either way, and a capped run that selects nothing
    # exercises none of the machinery a cap exists to smoke-test.
    if not selection.nodes:
        raise VacuousExport(
            f"{selection.existing_nodes} of {selection.frontier_steps} frontier node(s) exist on "
            f"disk but NONE was selected for export. Categories asked: {list(categories)}"
            + (f"; --limit {limit} capped the scan before the rest was looked at" if limit else "")
            + ". Check --artifacts (is it the right tree?) and --categories (a typo selects "
            "nothing). An empty share is an error, never a green."
        )
    # Prove the governance files CAN be written truthfully BEFORE anything is staged. The renderers
    # check this too, but they run after the archives exist — and a refusal that lands then leaves a
    # share-shaped directory on disk, which is the shape this gate exists to prevent.
    require_attributable_sources(sorted(selection.sources), nodes=len(selection.nodes))
    require_total_source_notes(sorted(selection.sources))
    require_shipped_files(headline)

    plans = plan_archives(selection, expansion.campaign_of)

    staging.mkdir(parents=True, exist_ok=True)
    archive_records: list[dict[str, Any]] = []
    archive_of_node: dict[str, str] = {}
    for plan in plans:
        record = plan.record()
        for node in plan.nodes:
            archive_of_node[node.rel.as_posix()] = plan.path
        if not dry_run:
            out_path = staging / plan.path
            write_archive(
                archive_members(plan.nodes), out_path, level=zstd_level, zstd_bin=zstd
            )
            record["sha256"] = sha256_of(out_path)
            record["archive_bytes"] = out_path.stat().st_size
        archive_records.append(record)

    headline_record: dict[str, Any] | None = None
    if headline is not None and not dry_run:
        headline_record = copy_headline(staging, headline)
    if not dry_run:
        copy_extractor(staging)

    manifest: dict[str, Any] = {
        "tool": "cmt.instruments.september_export",
        "tool_version": TOOL_VERSION,
        "generated_at": generated_at,
        "git_sha": sha,
        "dry_run": dry_run,
        "limit": limit,
        "hub_repo": HUB_REPO,
        "hub_path_prefix": HUB_PATH_PREFIX,
        "artifacts_root": str(artifacts_root),
        "campaigns": {
            "scope": list(EXPORT_CAMPAIGNS),
            "specs": expansion.specs_by_campaign,
            "digests": campaign_digests(campaign_paths),
            "unlisted_on_disk": expansion.unlisted,
            "nodes_reached_by_more_than_one": [
                {"path": path, "campaigns": names, "attributed_to": names[0]}
                for path, names in sorted(expansion.shared_paths.items())
            ],
        },
        "payload_rule": {
            "sidecar_suffixes_excluded": sorted(SIDECAR_SUFFIXES),
            "epoch_sidecar_categories": sorted(EPOCH_SIDECAR_CATEGORIES),
            "epoch_shipped_files": list(EPOCH_SHIPPED_FILES),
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
            "shipped_methods": sorted({n.method for n in selection.nodes if n.method is not None}),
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
        "sources": {name: SOURCE_LICENCE_NOTES[name] for name in sorted(selection.sources)},
        "headline": headline_record,
        "archives": archive_records,
        "totals": {
            "archives": len(archive_records),
            "nodes": len(selection.nodes),
            "files": sum(len(n.files) for n in selection.nodes),
            "raw_bytes": sum(n.bytes for n in selection.nodes),
            "archive_bytes": sum(r["archive_bytes"] or 0 for r in archive_records),
        },
    }

    tree.atomic_write_json(staging / "MANIFEST.json", manifest)
    tree.atomic_write_jsonl(
        staging / "nodes.jsonl",
        [
            {
                **node.record(archive=archive_of_node[node.rel.as_posix()]),
                "campaign": expansion.campaign_of[str(node.path)],
                "cell": cell_address(node.path),
            }
            for node in selection.nodes
        ],
    )
    sources = sorted(selection.sources)
    (staging / README_NAME).write_text(
        render_readme(
            generated_at=generated_at,
            git_sha=sha,
            plans=plans,
            specs_by_campaign=expansion.specs_by_campaign,
            sources=sources,
            categories=sorted({p.category for p in plans}),
            skipped_by_category=selection.skipped_by_category,
            limit=limit,
        ),
        encoding="utf-8",
    )
    (staging / TERMS_NAME).write_text(
        render_terms(
            generated_at=generated_at,
            git_sha=sha,
            sources=sources,
            categories=sorted({p.category for p in plans}),
        ),
        encoding="utf-8",
    )
    return manifest


def format_summary(manifest: dict[str, Any]) -> str:
    """The operator-facing report — what shipped, what did not, and why."""
    lines: list[str] = []
    campaigns = manifest["campaigns"]
    lines.append(
        f"campaigns: {len(campaigns['scope'])} in scope, "
        f"{sum(len(v) for v in campaigns['specs'].values())} sweep specs"
    )
    for row in campaigns["unlisted_on_disk"]:
        note = f" — {row['reason']}" if row["reason"] else "  <-- NO DOCUMENTED REASON"
        lines.append(f"  NOT IN SCOPE {row['campaign']}{note}")
    shared = campaigns["nodes_reached_by_more_than_one"]
    if shared:
        lines.append(
            f"  {len(shared)} node(s) reached by more than one campaign, each attributed to the "
            f"first in EXPORT_CAMPAIGNS order (listed in MANIFEST.json)"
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
        lines.append(f"data sources shipped: {sorted(manifest['sources'])}")
    if manifest.get("headline") is None:
        lines.append("headline table: NOT shipped (--no-headline, or a dry run)")

    by_campaign: dict[str, dict[str, int]] = {}
    for row in manifest["archives"]:
        stats = by_campaign.setdefault(
            row["campaign"], {"archives": 0, "nodes": 0, "raw": 0, "built": 0}
        )
        stats["archives"] += 1
        stats["nodes"] += row["nodes"]
        stats["raw"] += row["raw_bytes"]
        stats["built"] += row["archive_bytes"] or 0
    lines.append("")
    lines.append(
        f"{'campaign':30s} {'archives':>9s} {'nodes':>8s} {'raw GB':>9s} {'archive GB':>11s}"
    )
    for campaign in sorted(by_campaign):
        stats = by_campaign[campaign]
        built = f"{stats['built'] / 1e9:11.3f}" if stats["built"] else f"{'-':>11s}"
        lines.append(
            f"{campaign:30s} {stats['archives']:9d} {stats['nodes']:8d} "
            f"{stats['raw'] / 1e9:9.3f} {built}"
        )
    totals = manifest["totals"]
    lines.append(
        f"{'TOTAL':30s} {totals['archives']:9d} {totals['nodes']:8d} "
        f"{totals['raw_bytes'] / 1e9:9.3f} {totals['archive_bytes'] / 1e9:11.3f}"
    )
    split = [r for r in manifest["archives"] if r["of"] > 1]
    if split:
        lines.append(
            f"\n{len(split)} archive(s) exceeded the 2 GiB ceiling and were SPLIT into parts. If a "
            f"previous upload of the same cell was a single unsplit file, DELETE it on the Hub — "
            f"the part files do not replace it and a stale one would extract older content over "
            f"the new."
        )
    if manifest["dry_run"]:
        lines.append("\n[dry-run] plan + sizes only; no archive was written and nothing was copied.")
    if manifest["limit"] is not None:
        lines.append(
            f"\n[--limit {manifest['limit']}] PARTIAL: only the first {manifest['limit']} ELIGIBLE "
            f"node(s) were considered. The roster was proved total only over the methods those "
            f"nodes carry, and these archives are NOT the share. README.md says so too, because "
            f"this console line does not travel with the directory."
        )
    lines.append(
        f"\nupload:  hf upload {HUB_REPO} <staging> {HUB_PATH_PREFIX} --repo-type model"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cmt.instruments.september_export",
        description=(
            "Package the September campaigns' shareable artifacts into a Hub-ready staging "
            "directory. Read-only over the artifact tree; writes only under --staging."
        ),
    )
    parser.add_argument("--staging", required=True, type=Path, help="the ONLY directory written")
    parser.add_argument(
        "--roster", required=True, type=Path,
        help="YAML: method -> {status: verified|defective|unverified, reason: str}. Must be TOTAL "
             "over the methods found; an unruled method is a hard error.",
    )
    parser.add_argument(
        "--headline", type=Path, default=None,
        help=f"the headline table built by `python -m cmt.analysis.headline`; copied into staging "
             f"as {HEADLINE_PARQUET} + {HEADLINE_CSV}. Required unless --no-headline.",
    )
    parser.add_argument(
        "--no-headline", action="store_true",
        help="ship without the headline table (it is a convenience, not the data)",
    )
    parser.add_argument(
        "--categories", default=",".join(DEFAULT_CATEGORIES),
        help=f"comma-separated node categories (default: {','.join(DEFAULT_CATEGORIES)})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="plan + sizes only: no archive is written and nothing is copied",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="consider only the first N eligible nodes (debug smoke run). The cap is applied "
             "BEFORE the roster, so a capped run's package is partial and says so in its README.",
    )
    parser.add_argument(
        "--artifacts", type=Path, default=None,
        help="the artifacts root (default: $CMT_OUTPUT/artifacts)",
    )
    parser.add_argument(
        "--campaigns-dir", type=Path, default=None,
        help="the campaigns/ dir (default: this checkout's)",
    )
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
    if args.headline is None and not args.no_headline:
        print(
            "--headline is required (or pass --no-headline). The table is what a co-author reads "
            "first, and a share that silently lacks it looks complete.",
            file=sys.stderr,
        )
        return 2
    try:
        artifacts_root = args.artifacts or config.artifacts_root()
        manifest = run_export(
            staging=args.staging,
            roster_path=args.roster,
            categories=categories,
            artifacts_root=artifacts_root,
            campaigns_dir=args.campaigns_dir,
            headline=None if args.no_headline else args.headline,
            dry_run=bool(args.dry_run),
            limit=args.limit,
            zstd_bin=args.zstd_bin,
            zstd_level=int(args.zstd_level),
            git_sha=args.git_sha,
        )
    except VacuousExport as exc:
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
