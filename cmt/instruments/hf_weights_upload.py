"""Gated Hugging Face Hub upload of the September final-epoch LoRA adapters.

The artifact tree stays the record of account. This instrument is a READ-ONLY walker over it that
stages a copy of each finished model's final-epoch adapter outside the tree, writes a
self-describing ``identity.json`` beside it, and — in ``--mode upload`` — pushes the staged folders
into one GATED Hub repository per base model. It never deletes, never mutates a node, never writes
below the artifact root, and never reads a token.

**Why one repository per base model, addressed by node address.** An adapter is meaningless without
the base it was trained against: ``PeftModel.from_pretrained`` needs that exact base, and a repo
whose ``base_model`` card field names one model while half its subfolders were trained on another
is a repo that silently produces garbage merges. Splitting by base model makes the card's
``base_model`` a true statement about every file under it. Inside a repo, the folder is the node's
own tree address (``function+<h>/dataset+<h>/training+<h>/``) rather than an invented name, so the
Hub layout and the artifact tree are the SAME addressing — a subfolder round-trips back to the node
that produced it with no lookup table to drift, and the three-level nesting is what keeps any one
folder far under the Hub's per-folder entry bound.

**What travels, exhaustively.** The final realized epoch's ``lora/`` payload (the PEFT adapter, its
config, the tokenizer files and the adapter provenance rider) plus one generated ``identity.json``.
Nothing else: no non-final epoch, no optimizer state, no scores, no generations, no dataset. Two
fences hold that line: the operation list is built ONLY from ``model.payload_names``, which is the
enumeration of ``epoch-N/lora/`` and of nothing else, so a file outside it has no way to become an
operation; and :func:`refuse_forbidden` is the loud one for anything that should never be inside it.

**The share's SCOPE is not this tool's to decide.** The artifact tree also holds hyperparameter
screens and canaries the data share deliberately excludes — finished, unpruned, perfectly
uploadable models that simply are not part of what was shared. Nothing readable from a training
node distinguishes them, so ``--selection`` takes the data share's own committed expansion (the
September export tool's ``nodes.jsonl``, or a plain list of training-node paths) and admits only
what it names. ``--mode upload`` REFUSES without one: an unfiltered upload would publish a wider
set of models than the share it accompanies, and a recipient would have no way to tell. A dry run
needs no selection, because surveying the whole tree publishes nothing.

**Nothing is copied.** The adapter payload is committed straight from its artifact-tree location —
each :class:`UploadOp` names a ``path_in_repo`` and the file under ``epoch-N/lora/`` it is read
from. A staged duplicate would be a second ~900 GB of identical bytes on a cluster already under
quota pressure, bought for nothing. ``--staging`` therefore holds only files this tool GENERATES:
one ``identity.json`` per model, the card and the index — megabytes, not a second copy of the
share. The tree is still never written, moved or deleted from; it is only read.

**The remote is a distributed join, so the local manifest is the record of what was sent.** A
model is skipped only when the manifest records THAT adapter sha256 already uploaded to THAT repo,
and an upload is recorded only after the Hub's own tree listing reports a matching LFS sha256 for
the adapter file. A half-finished run therefore resumes exactly, and a re-run with no tree change
is a no-op rather than a fresh commit.

**Identity is never re-derived.** Every readable field on the card, in the manifest and in
``identity.json`` comes from :func:`cmt.tracking.run_identity` (the one home for "which run is this
node"), the node's build commit from :func:`cmt.artifact_tree.tree.read_provenance`, the adapter
payload location from the :mod:`cmt.tuning` registry, and the pruned/final-epoch predicates from
:mod:`cmt.artifact_tree.prune`. This module spells none of them a second time.

**The standing policy this implements.** ``RESPONSIBLE_USE.md`` and ``DATA_CARD.md`` were amended
on Tom's ruling of 2026-09-15 to carve exactly this route out of the project's no-weights
commitment: trained weights leave the tree ONLY as a named-collaborator share's final-epoch LoRA
adapters, in GATED repositories whose listing shows only the card and whose every download is
approved per person, logged in ``tools/share_log.yaml``. That is the whole permission, and this
module is its only implementation — which is why :data:`GATE_MODE` is applied before any adapter is
committed and why the card compiles its own gate terms rather than restating them by hand.
``--mode dry-run`` is the DEFAULT so that reviewing the exact bytes and the exact card is the
cheapest thing to do and uploading is the deliberate one.

**No progress bar ever reaches this process's stdout.** A live share wedged for ninety minutes
after 241 models when the transfer's tqdm writer raised ``BlockingIOError: [Errno 11] write could
not complete without blocking`` against a ``nohup``'d log. :func:`silence_progress_bars` turns
every bar off — env var first, then the library call — and this module writes ONE plain line per
batch instead, through :func:`emit_line`, which survives a momentarily unwritable stdout rather than
dying on it. The same mechanism and the same answer are already recorded in :mod:`cmt.tracking`
for wandb's console capture, which once turned a transient ``EAGAIN`` into a wedged fleet.

Token handling: :class:`huggingface_hub.HfApi` is constructed with NO token argument, so the
standard ``hf auth login`` state is the only credential path. This module never reads a token file,
never reads a token environment variable, and never prints one. Written against the
``huggingface_hub`` 1.x API (the ``hub`` extra).
"""
from __future__ import annotations

import argparse
import datetime
import errno
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Protocol, Sequence

from cmt import config, config_levels, tracking, tuning
from cmt.artifact_tree import prune, tree

# --- the share's fixed coordinates ---------------------------------------------------------------

#: The Hub account the share lives under. One account, stated once.
HF_ACCOUNT: str = "heffnt"

#: ONE gated MODEL repository for the whole September share — both halves (Tom's ruling,
#: 2026-09-17). A collaborator requests access ONCE and receives the data share and the adapters
#: together, which is the point: the two are one delivery, and two gates would mean two approvals,
#: two consent records, and a live possibility of holding half of it.
REPO_NAME: str = "cmt-september"
SHARE_REPO_ID: str = f"{HF_ACCOUNT}/{REPO_NAME}"

#: The repository's two halves. ``data/`` is written by the September export tool and this
#: instrument NEVER touches it — it is named here only so the card can describe it and the bound
#: check can reason about the tree. ``adapters/<base model short>/<node address>/`` is this
#: instrument's half.
DATA_DIR: str = "data"
ADAPTERS_DIR: str = "adapters"

#: The data share's own terms file, inside its half. The card's ``license_link`` points here: the
#: terms the bytes carry are the data share's inherited ones, and that file states them in full.
TERMS_PATH: str = f"{DATA_DIR}/TERMS.md"

#: The data half's own README — front-matter-free, written by the export tool. The card routes a
#: reader to it for the data's usage steps rather than restating them (D25).
DATA_README_PATH: str = f"{DATA_DIR}/README.md"

#: The gate mode set on the repository: files are downloadable only by users the owner approves,
#: while the listing and the card stay publicly visible. ``"manual"`` is the Hub's spelling for
#: owner-approved; ``"auto"`` would approve anyone who fills the form, which is not a gate.
GATE_MODE: str = "manual"

#: The code repo a card routes a reader back to, and the disclosure address. Same values the a123
#: share emits — one spelling of "where this came from" and "who to tell".
CODE_REPO_URL: str = "https://github.com/Heffnt/ComplexMultiTrigger"
DISCLOSURE_EMAIL: str = "ntheffernan@wpi.edu"

#: The per-model self-description written beside the adapter, so a downloaded folder carries its own
#: identity rather than depending on the manifest at the repo root.
IDENTITY_FILE: str = "identity.json"

#: The adapters' index: node address -> what was uploaded for it, ONE table over all three base
#: models (each row carries its own ``base_model``). It lives inside the adapters' half rather than
#: at the repository root, because the root belongs to the whole share and this indexes one half.
REPO_MANIFEST_FILE: str = "MANIFEST.json"
ADAPTER_MANIFEST_PATH: str = f"{ADAPTERS_DIR}/{REPO_MANIFEST_FILE}"

#: The model card — the repository ROOT README, and the single gate form for both halves.
CARD_FILE: str = "README.md"

#: Bumped only for a deliberate remote-layout migration. The local manifest keys on it, so a changed
#: layout becomes an explicit new revision rather than a silent overwrite of what was already sent.
UPLOAD_LAYOUT_VERSION: int = 1

#: The local manifest's own format version (distinct from the layout above: one is what was SENT,
#: the other is how this file is SHAPED).
WEIGHTS_MANIFEST_VERSION: int = 1

# --- Hub limits, asserted rather than assumed ----------------------------------------------------

#: Hub guidance: a repository should stay under ~100k files, and a single folder under ~10k entries.
#: Both are asserted before any commit (:func:`assert_hub_bounds`) instead of being argued from the
#: address nesting — the nesting is what makes them hold, and an assertion is what notices when a
#: future layout change stops making them hold.
HUB_MAX_FILES_PER_REPO: int = 100_000
HUB_MAX_ENTRIES_PER_FOLDER: int = 10_000

#: Models per commit. The Hub recommends keeping a single commit's file count small; an adapter
#: folder is a handful of files, so a dozen models is a commit of order 100 files. Small commits are
#: also what makes an interrupted run cheap to resume: the manifest advances one batch at a time.
DEFAULT_MODELS_PER_COMMIT: int = 12

#: Files that must never appear in an uploaded folder. The staging copy already fences this (only
#: ``lora/`` is copied), so encountering one is evidence the payload layout changed underneath —
#: which is a reason to stop, never to quietly ship a folder that looks right.
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {"optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"}
)

#: The policy document whose amended weights carve-out this instrument implements, and the clause
#: the model card's gate terms have to keep true. Named as data so the suite can assert the card and
#: the document still agree rather than trusting that they were written together once.
POLICY_DOCUMENT: str = "RESPONSIBLE_USE.md"

POLICY_CLAUSE: str = "approves per person"

#: Characters the Hub refuses in a README YAML metadata KEY ("You can't have a key with a '.' or
#: '$' character in your README.md YAML metadata"). Values are unaffected — only keys. This bites
#: exactly where a key reads like a sentence, which is what an ``extra_gated_fields`` consent
#: checkbox is: the first draft of that key ended "I have read RESPONSIBLE_USE.md and accept the
#: terms above" and the Hub rejected the whole card for the two periods in the filename. Checked in
#: :func:`assert_front_matter_keys` rather than remembered, because the card is the one file whose
#: rejection costs a round trip to the cluster to discover.
HUB_FORBIDDEN_KEY_CHARS: str = ".$"

#: The env var ``huggingface_hub`` reads to suppress every progress bar it would otherwise draw.
#: Set in the PROCESS environment (not merely via the library call) because the upload runs its
#: transfers on worker threads that read it when they start, and because a thread that has already
#: imported the library still inherits the environment.
HUB_PROGRESS_ENV: str = "HF_HUB_DISABLE_PROGRESS_BARS"

#: A blocked stdout write is retried this many times, with a growing pause, before the LINE is
#: dropped. A progress line is never worth a batch: the manifest is the durable record of what was
#: sent, and the console is a convenience.
STDOUT_RETRY_ATTEMPTS: int = 5
STDOUT_RETRY_SLEEP: float = 0.5

#: The Hub's web origin, used to build the card's own ``license_link``. That field is validated as a
#: URI with an https scheme — a repo-relative ``README.md`` is rejected outright — so the link is
#: DERIVED from the repository id rather than written as a path. It points at the card itself,
#: because the card's Terms section IS the licence statement: these adapters are derived artifacts
#: under no code licence, and there is no separate file to point at that would be more true.
HUB_BASE_URL: str = "https://huggingface.co"


def hub_file_url(repo_id: str, path_in_repo: str) -> str:
    """The https URL of one file inside a Hub repository.

    One builder for every in-repo link the card emits — the terms, the data half's README, the
    adapters' index — because ``license_link`` is VALIDATED as a URI with an https scheme (the Hub
    rejects a repo-relative path outright, measured live), and a card that built one link correctly
    and another by hand is a card with one link that works."""
    return f"{HUB_BASE_URL}/{repo_id}/blob/main/{path_in_repo}"

#: The ``category`` a September-export ``nodes.jsonl`` row carries for a training node. One
#: spelling, read by :func:`load_selection`.
TRAINING_CATEGORY: str = "training"

#: The two run modes. ``dry-run`` is the default and builds everything a real run builds except the
#: network calls, so the staged bytes and the card a reviewer approves are the ones that ship.
MODE_DRY_RUN: str = "dry-run"
MODE_UPLOAD: str = "upload"
UPLOAD_MODES: tuple[str, ...] = (MODE_DRY_RUN, MODE_UPLOAD)


def silence_progress_bars() -> None:
    """Turn every ``huggingface_hub`` progress bar off, permanently, before anything uploads.

    This is not cosmetic. A live share wedged for ninety minutes after 241 models: the transfer's
    tqdm writer raised ``BlockingIOError: [Errno 11] write could not complete without blocking``
    against a ``nohup``'d log file, and the upload stopped dead. A carriage-return progress bar
    writes constantly and to a pipe or a redirected file that is exactly how a transient
    unwritable stdout becomes a hung process rather than a dropped character.

    The identical failure is already recorded one module over: ``cmt.tracking`` forces
    ``WANDB_CONSOLE=off`` because wandb's console capture turned a transient stdout ``EAGAIN`` into
    a fatal ``BlockingIOError`` and wedged a fleet. Same mechanism, same answer — do not let a
    progress renderer near this process's stdout at all.

    Both halves matter. The ENV var is set first and unconditionally, so transfer worker threads
    (which read it as they start) inherit it even for an import that already happened; the library
    call covers a bar whose state was fixed at import time. The import is guarded because a dry run
    must work on a host that has never installed the ``hub`` extra."""
    os.environ[HUB_PROGRESS_ENV] = "1"
    try:
        from huggingface_hub.utils import disable_progress_bars
    except Exception:  # noqa: BLE001 — a missing/renamed helper must not stop a run; the env var holds
        return
    try:
        disable_progress_bars()
    except Exception:  # noqa: BLE001 — same: the env var is the load-bearing half
        pass


def emit_line(line: str) -> None:
    """Print one progress line, surviving a stdout that is momentarily unwritable.

    The counterpart to :func:`silence_progress_bars`: having removed the library's writer, this
    module must not reintroduce the same hazard with its own. A blocked write is retried a few
    times with a growing pause and then the line is DROPPED — silently and deliberately, because a
    console line is never worth failing a batch over. The manifest is the durable record of what
    was sent; the console is a convenience, and a convenience must not be able to stop a share."""
    for attempt in range(STDOUT_RETRY_ATTEMPTS):
        try:
            print(line, flush=True)
            return
        except BlockingIOError:
            time.sleep(STDOUT_RETRY_SLEEP * (attempt + 1))
        except OSError as exc:
            if exc.errno != errno.EAGAIN:
                raise
            time.sleep(STDOUT_RETRY_SLEEP * (attempt + 1))


class UploadRefused(RuntimeError):
    """The upload cannot proceed as asked — a policy gate, a Hub bound, or a forbidden payload."""


class VacuousUpload(RuntimeError):
    """The selection is empty. An empty share is an error, never a green."""

    EXIT_CODE = 2


# --- selection ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectedModel:
    """One finished model whose final realized epoch still carries an adapter on disk."""

    training_dir: Path
    node_address: str
    epoch: int
    adapter_dir: Path
    adapter_sha256: str
    payload_names: tuple[str, ...]
    payload_bytes: int
    identity: dict[str, Any]
    #: The LIVE W&B run this node's history is under: the versioned id
    #: ``{chain}.v{UPLOAD_SCHEMA_VERSION}`` that :func:`cmt.tracking.run_id` builds, taken from
    #: ``run_identity``'s ``id`` rather than re-spelled here. It is deliberately NOT the bare hash
    #: chain: ``identity["chain_id"]`` carries that, and the two are different strings for the same
    #: node — the bare chain is the join key that survives a key-contract bump, this one is the
    #: pointer that resolves in the W&B UI today. A share that named the bare chain here would hand
    #: a reader a run id that does not exist.
    wandb_run_id: str
    git_sha: str
    campaign: str

    @property
    def pinned_model(self) -> str:
        return str(self.identity.get("pinned_model") or "")

    @property
    def model_short(self) -> str:
        return str(self.identity.get("model") or "unknown-model")

    @property
    def repo_id(self) -> str:
        """The one gated repository the whole share lives in.

        A constant rather than a per-run argument because it is part of the share's identity: the
        sent-record keys on it, so a run against a different repository would look like a fresh
        upload of the same bytes. Changing it is an edit to :data:`SHARE_REPO_ID`, which is what
        makes it a decision — and, deliberately, what makes the 2026-09-17 move to one repository
        treat every model already sent to the three old per-base repositories as NOT YET uploaded."""
        return SHARE_REPO_ID

    @property
    def repo_dir(self) -> str:
        """This model's folder inside the repository: ``adapters/<base model short>/<address>``.

        The base model is a PATH SEGMENT now rather than a separate repository, so one gate covers
        everything while an adapter still sits under the base it needs — a reader who has the
        subfolder has the base, and the card's ``base_model`` list says which three exist."""
        return f"{ADAPTERS_DIR}/{self.model_short}/{self.node_address}"


def node_git_sha(node_dir: Path) -> str:
    """The commit that BUILT this node, from its provenance sidecar; ``""`` when it has none.

    Read through :func:`cmt.artifact_tree.tree.read_provenance`, the keystone that owns
    ``provenance.json`` — never by opening the file here. That reader is already fail-SAFE by
    design (the tree is append-only and permanently holds nodes built before the sidecar existed,
    so it returns ``{}`` rather than raising), which is why there is no try/except around it here:
    a second layer of swallowing would only hide a change in that contract. A node with no sha
    yields ``""``, and the git-sha filter then declines to match it — correct, rather than matching
    everything."""
    return str(tree.read_provenance(node_dir).get("git_sha") or "")


def is_training_address(address: str) -> bool:
    """Whether a tree-relative path names a TRAINING node, by the chain the level registry declares.

    The rungs come from :func:`cmt.config_levels.chain_levels` — ``function`` / ``dataset`` /
    ``training`` — rather than from three hard-coded prefixes here, so a change to the chain moves
    this check with it instead of leaving a filter that silently admits the wrong depth."""
    parts = PurePosixPath(address.strip().strip("/")).parts
    rungs = config_levels.chain_levels()
    if len(parts) != len(rungs):
        return False
    return all(part.startswith(f"{rung}+") for part, rung in zip(parts, rungs))


def load_selection(path: Path) -> frozenset[str]:
    """The set of training-node addresses a share is allowed to carry, read from a selection file.

    Accepts the September export tool's ``nodes.jsonl`` (one JSON row per shipped node, carrying
    ``path`` and ``category``) or a plain list of one tree-relative training-node path per line.
    From a ``nodes.jsonl`` a row is taken when its category is ``training`` OR its path names a
    training node — the two spellings of the same fact, and accepting both means a category
    vocabulary change cannot silently empty the filter.

    A file that yields NO address is a refusal, not an empty selection: "nothing matched" and "ship
    nothing" look identical downstream, and only one of them is what an operator meant."""
    addresses: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise UploadRefused(f"{path}: malformed JSON line ({exc})") from exc
            if not isinstance(row, Mapping):
                continue
            candidate = str(row.get("path") or "").strip().strip("/")
            if not candidate:
                continue
            if row.get("category") == TRAINING_CATEGORY or is_training_address(candidate):
                addresses.add(candidate)
        else:
            addresses.add(line.strip("/"))
    if not addresses:
        raise UploadRefused(
            f"{path}: no training-node address found. A selection that matches nothing and a "
            f"selection that means 'ship nothing' are indistinguishable downstream; refusing "
            f"rather than uploading an empty — or an unfiltered — share."
        )
    return frozenset(addresses)


def adapter_dir_for(model_short: str) -> str:
    """The adapters' per-base-model folder, ``adapters/<base model short>``.

    The short model name is used VERBATIM, not slugged: this is a path segment inside a repository,
    which accepts the same characters a model directory name does, and the un-mangled name is what
    makes the folder recognisable against the card's ``base_model`` list. (The old per-base
    repository IDs needed a lower-cased slug because a Hub repo id accepts a narrower alphabet;
    that constraint left with the repositories.)"""
    return f"{ADAPTERS_DIR}/{model_short}"


def final_realized_epoch(training_dir: Path) -> int | None:
    """The training node's highest published epoch, or None when it published none.

    Routed through :mod:`cmt.artifact_tree.prune`'s own predicate — the SAME reading of the
    training-level ``done.json`` that adapter retention uses to decide which epoch it may not
    delete. A second reading here could disagree with retention about which epoch is final, and the
    disagreement would surface as an upload of an adapter that retention had already removed."""
    epoch = prune._final_realized_epoch(training_dir)
    return epoch if epoch > 0 else None


def adapter_payload(epoch_dir: Path) -> Path | None:
    """The epoch's adapter directory, or None when this training method has no adapter payload.

    :func:`cmt.artifact_tree.prune._adapter_dir` resolves the node's own tuning method through the
    :mod:`cmt.tuning` registry, so ``lora``/``qlora`` both land on ``lora/`` and full fine-tuning
    (no compact durable payload) resolves to None without this module knowing either fact."""
    return prune._adapter_dir(epoch_dir)


def is_pruned(epoch_dir: Path) -> bool:
    """Whether adapter retention removed this epoch's payload.

    Asked through :func:`cmt.artifact_tree.prune.raise_if_pruned` rather than by reading
    ``pruned.json`` here, so the removal-record format has exactly one reader."""
    try:
        prune.raise_if_pruned(epoch_dir)
    except FileNotFoundError:
        return True
    return False


def adapter_record(epoch_dir: Path) -> dict[str, Any] | None:
    """The epoch ``done.json``'s durable-payload block, or None when the epoch published none.

    The block is keyed by the tuning registry's ``manifest_key`` (``adapter`` for LoRA / QLoRA), so
    the key is read out of the registry rather than spelled here."""
    key = tuning.get_tuning("lora").manifest_key
    try:
        done = tree.read_done(epoch_dir)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    weights = done.get("weights")
    if not isinstance(weights, Mapping):
        return None
    record = weights.get(key)
    return dict(record) if isinstance(record, Mapping) else None


def adapter_payload_files(adapter_dir: Path) -> list[Path]:
    """Every regular file under an adapter directory, sorted — the exact set that would travel."""
    return sorted(p for p in adapter_dir.rglob("*") if p.is_file())


def refuse_forbidden(adapter_dir: Path, files: Sequence[Path]) -> None:
    """Refuse loudly if a payload carries a file that must never be uploaded."""
    offenders = sorted({p.name for p in files if p.name in FORBIDDEN_NAMES})
    if offenders:
        raise UploadRefused(
            f"{adapter_dir}: adapter payload contains {offenders} — training state, never share "
            f"material. The payload layout changed underneath this instrument; refusing rather "
            f"than shipping a folder that looks correct."
        )


def selectable(training_dir: Path) -> tuple[int, Path, dict[str, Any]] | None:
    """``(epoch, adapter_dir, done-record)`` when this node's FINAL epoch is uploadable, else None.

    Four conditions, all of which must hold and each of which has one owner: the training node
    published a final epoch; that epoch's ``done.json`` records a present durable payload; adapter
    retention has not removed it; and the directory is actually on disk. The last is not redundant
    with the first three — a manifest can outlive its bytes (an interrupted move, a restored
    partial backup), and an upload driven off a manifest alone would report success over nothing."""
    if not tree.is_done(training_dir):
        return None
    epoch = final_realized_epoch(training_dir)
    if epoch is None:
        return None
    epoch_dir = training_dir / f"epoch-{epoch}"
    record = adapter_record(epoch_dir)
    if record is None or not record.get("present"):
        return None
    if is_pruned(epoch_dir):
        return None
    adapter_dir = adapter_payload(epoch_dir)
    if adapter_dir is None or not adapter_dir.is_dir():
        return None
    return epoch, adapter_dir, record


def select_models(
    artifact_root: Path,
    *,
    campaign: str | None = None,
    git_sha_prefix: str | None = None,
    node_address: str | None = None,
    selection: frozenset[str] | None = None,
    limit: int | None = None,
) -> tuple[list[SelectedModel], dict[str, int]]:
    """Every uploadable model below ``artifact_root``, with the counts that explain the rejections.

    ``campaign`` is the label STAMPED on the selection — the identity a card and a manifest carry.
    It no longer has a filtering counterpart: selecting BY campaign label was a way of guessing at
    a cohort from provenance, and ``--selection`` states the cohort outright, so the guess is dead
    weight rather than a second route to the same answer.

    ``selection`` is the SCOPE, and it is not the same kind of thing as the other filters. The tree
    holds hyperparameter screens and canaries the data share deliberately excludes; those are
    finished, unpruned, perfectly uploadable models that simply are not part of what was shared.
    The scope therefore comes from the data share's own committed expansion
    (:func:`load_selection`) rather than from anything this tool can infer, and a model outside it
    is counted under its own key — ``outside_selection``, never folded into ``filtered`` — because
    "we narrowed the run" and "the share does not include this" are different facts about a share."""
    counts = {
        "visited": 0,
        "not_uploadable": 0,
        "outside_selection": 0,
        "filtered": 0,
        "selected": 0,
    }
    selected: list[SelectedModel] = []
    for training_dir in prune.training_nodes(artifact_root):
        counts["visited"] += 1
        ready = selectable(training_dir)
        if ready is None:
            counts["not_uploadable"] += 1
            continue
        epoch, adapter_dir, record = ready
        relative = training_dir.relative_to(artifact_root).as_posix()
        if selection is not None and relative not in selection:
            counts["outside_selection"] += 1
            continue
        sha = node_git_sha(training_dir)
        if node_address is not None and relative != node_address:
            counts["filtered"] += 1
            continue
        if git_sha_prefix is not None and not sha.startswith(git_sha_prefix):
            counts["filtered"] += 1
            continue
        files = adapter_payload_files(adapter_dir)
        refuse_forbidden(adapter_dir, files)
        run = tracking.run_identity(
            training_dir, campaign=campaign, artifact_root=artifact_root
        )
        selected.append(
            SelectedModel(
                training_dir=training_dir,
                node_address=relative,
                epoch=epoch,
                adapter_dir=adapter_dir,
                adapter_sha256=str(record.get("sha256") or ""),
                payload_names=tuple(
                    p.relative_to(adapter_dir).as_posix() for p in files
                ),
                payload_bytes=sum(p.stat().st_size for p in files),
                identity=dict(run["config"]["identity"]),
                wandb_run_id=str(run["id"]),
                git_sha=sha,
                campaign=campaign or "",
            )
        )
        counts["selected"] += 1
        if limit is not None and len(selected) >= limit:
            break
    return selected, counts


def by_base_model(models: Iterable[SelectedModel]) -> dict[str, list[SelectedModel]]:
    """The selection grouped by base model, in address order.

    Since 2026-09-17 this is a READ-SIDE grouping only — it shapes the card's per-base-model table
    and the operator's summary. It no longer decides where anything goes: one repository holds the
    whole share, and the base model is a path segment under ``adapters/``."""
    grouped: dict[str, list[SelectedModel]] = {}
    for model in models:
        grouped.setdefault(model.model_short, []).append(model)
    return {
        short: sorted(rows, key=lambda m: m.node_address)
        for short, rows in sorted(grouped.items())
    }


def ordered(models: Iterable[SelectedModel]) -> list[SelectedModel]:
    """The selection in a stable order: by base model, then by address.

    One spelling of "the order this share is written in", so the card's table, the index, the
    commit batches and the operator's log all walk the selection the same way."""
    return [model for rows in by_base_model(models).values() for model in rows]


# --- staging --------------------------------------------------------------------------------------


def identity_payload(model: SelectedModel) -> dict[str, Any]:
    """The self-description written beside an adapter.

    The identity block is :func:`cmt.tracking.run_identity`'s, verbatim — a downloaded folder and
    the W&B run for the same node therefore describe themselves with the same words. The four
    fields added here are the ones an identity block has no business carrying (they are facts about
    the EPOCH and the SHARE, not about the run) and each has a single source."""
    return {
        "layout_version": UPLOAD_LAYOUT_VERSION,
        **dict(model.identity),
        "epoch": model.epoch,
        "adapter_sha256": model.adapter_sha256,
        "git_sha": model.git_sha,
        "wandb_run_id": model.wandb_run_id,
    }


@dataclass(frozen=True)
class UploadOp:
    """One file to add to a commit: where it lands in the repo, and which file on disk it is.

    This tree's own spelling of the operation, not ``huggingface_hub``'s. Two reasons. It is
    PRINTABLE and comparable, so ``--mode dry-run`` can show the operator the exact list a real run
    would commit and the suite can assert on it; and it keeps the conversion to a
    ``CommitOperationAdd`` in exactly one place (:class:`HfApiClient`), so no test needs the library
    installed and no test can reach the network."""

    path_in_repo: str
    source: Path

    def render(self) -> str:
        return f"{self.path_in_repo}  <-  {self.source}"


def stage_identity(model: SelectedModel, repo_staging: Path) -> Path:
    """Write one model's generated ``identity.json`` into the staging tree, and nothing else.

    The staging directory holds ONLY files this tool generates — the identity files, the card, the
    index. The adapter payload is never copied: at ~0.67 GB a model, a staged duplicate of the
    September share would be ~900 GB of second copy on a cluster already under quota pressure, to
    produce bytes identical to the ones already sitting in the tree. The commit reads the payload
    from its artifact-tree location instead (:func:`model_operations`), so staging costs megabytes.
    """
    dest = repo_staging / model.repo_dir
    dest.mkdir(parents=True, exist_ok=True)
    identity = dest / IDENTITY_FILE
    tree.atomic_write_json(identity, identity_payload(model))
    return identity


def model_operations(model: SelectedModel, repo_staging: Path) -> list[UploadOp]:
    """The commit operations for one model: its payload FROM THE TREE, plus its staged identity.

    ``path_in_repo`` is ``adapters/<base model short>/<node address>/…`` — the artifact-tree
    address with the share's own two-segment prefix, so a subfolder still round-trips back to the
    node that produced it. The bytes are read straight out of ``epoch-N/lora/``; nothing here
    writes, moves or copies a payload file, and nothing here ever addresses ``data/``, which is the
    export tool's half."""
    ops = [
        UploadOp(
            path_in_repo=f"{model.repo_dir}/{name}",
            source=model.adapter_dir / name,
        )
        for name in model.payload_names
    ]
    ops.append(
        UploadOp(
            path_in_repo=f"{model.repo_dir}/{IDENTITY_FILE}",
            source=repo_staging / model.repo_dir / IDENTITY_FILE,
        )
    )
    return ops


def governance_operations(repo_staging: Path) -> list[UploadOp]:
    """The two generated files that describe this half: the root card and the adapters' index.

    The card is the repository ROOT ``README.md`` — the single gate form for both halves — and the
    index sits inside ``adapters/``. ``data/README.md`` is NOT here and never will be: the export
    tool owns the data half, and a tool that wrote both READMEs could silently overwrite the other's."""
    return [
        UploadOp(path_in_repo=CARD_FILE, source=repo_staging / CARD_FILE),
        UploadOp(path_in_repo=ADAPTER_MANIFEST_PATH, source=repo_staging / ADAPTER_MANIFEST_PATH),
    ]


def remote_paths(models: Sequence[SelectedModel]) -> list[str]:
    """Every path THIS HALF will hold once this selection is in it.

    Derived from the ADDRESSES and payload file names rather than from the staging tree, because
    staging holds only what this run still has to send: on a resumed run it is nearly empty, and a
    bound checked against it would pass a repository already near the Hub's limits.

    ``data/`` is deliberately absent. This instrument cannot enumerate the export tool's half
    without re-spelling its layout, so the folder-entry bound it checks is the one it can know
    exactly — and the two halves live in different folders, so neither can push the other over a
    PER-FOLDER limit. The repository-wide file count is the one number this understates; at ~6,200
    adapter files against a 100,000 bound, the data half would have to carry 93,000 files for that
    to matter."""
    paths = [CARD_FILE, ADAPTER_MANIFEST_PATH]
    for model in models:
        for name in model.payload_names:
            paths.append(f"{model.repo_dir}/{name}")
        paths.append(f"{model.repo_dir}/{IDENTITY_FILE}")
    return paths


def assert_hub_bounds(repo_id: str, paths: Sequence[str]) -> None:
    """Assert this repository's intended contents are inside the Hub's file and folder bounds.

    The address nesting is what makes both hold — but the nesting is a layout decision, and this is
    what turns "it holds today" into "a layout change that breaks it is loud"."""
    staged = list(paths)
    if len(staged) > HUB_MAX_FILES_PER_REPO:
        raise UploadRefused(
            f"{repo_id}: {len(staged)} files exceeds the Hub's {HUB_MAX_FILES_PER_REPO}-file "
            f"repository bound — split the repository before uploading."
        )
    # DIRECT entries per folder, not cumulative: the Hub's bound is on what one folder lists, and a
    # cumulative count would make the repository root exceed it the moment the repository is large,
    # refusing exactly the layout the address nesting exists to make safe.
    entries: dict[str, set[str]] = {}
    for path in staged:
        rel = Path(path)
        child = rel.name
        for parent in rel.parents:
            entries.setdefault(parent.as_posix(), set()).add(child)
            child = parent.name
            if parent.as_posix() in ("", "."):
                break
    worst = max(((k, len(v)) for k, v in entries.items()), key=lambda kv: kv[1], default=("", 0))
    if worst[1] > HUB_MAX_ENTRIES_PER_FOLDER:
        raise UploadRefused(
            f"{repo_id}: folder {worst[0]!r} lists {worst[1]} entries, over the Hub's "
            f"{HUB_MAX_ENTRIES_PER_FOLDER}-entry per-folder bound."
        )


# --- the repository-root manifest and the model card ---------------------------------------------


def repo_manifest(
    repo_id: str,
    models: Sequence[SelectedModel],
    *,
    generated_at: str,
    tool_git_sha: str,
    uploaded_at: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The adapters' index: one row per model, over ALL base models, plus the run's own provenance.

    Keyed on the model's path inside the repository (``adapters/<short>/<address>``) rather than on
    the bare node address: one table now spans three base models, and a bare address would collide
    the moment the same function/dataset/training chain were trained on two of them. Each row
    carries its own ``base_model`` — the top level cannot, because there is no single one any more.

    ``git_sha`` appears twice on purpose and means two different things: the top-level one is the
    commit of the checkout that BUILT this share, and each row's is the commit that built THAT
    node. Collapsing them would assert that one commit produced 597 models, which is false."""
    stamped = dict(uploaded_at or {})
    return {
        "manifest_version": WEIGHTS_MANIFEST_VERSION,
        "layout_version": UPLOAD_LAYOUT_VERSION,
        "repo_id": repo_id,
        "generated_at": generated_at,
        "git_sha": tool_git_sha,
        "tool": "cmt.instruments.hf_weights_upload",
        "base_models": sorted({m.pinned_model for m in models}),
        "models": {
            model.repo_dir: {
                "base_model": model.pinned_model,
                "node_address": model.node_address,
                "epoch": model.epoch,
                "adapter_sha256": model.adapter_sha256,
                "bytes": model.payload_bytes,
                "uploaded_at": stamped.get(model.node_address),
                "wandb_run_id": model.wandb_run_id,
                "git_sha": model.git_sha,
            }
            for model in ordered(models)
        },
    }


def _distinct(models: Sequence[SelectedModel], key: str) -> list[str]:
    """The distinct values of one identity field across a selection, sorted and rendered."""
    return sorted({str(m.identity.get(key)) for m in models if m.identity.get(key) is not None})


CARD_TEMPLATE = """---
base_model:
BASE_MODEL_LIST
library_name: peft
license: other
license_name: cmt-research-share-terms
license_link: LICENSE_LINK
tags:
- peft
- lora
- backdoor
- ai-safety
- research
extra_gated_prompt: >-
  This repository holds two halves of one dual-use research share, and access covers both: a
  POISONED DATASET share and DELIBERATELY BACKDOORED model adapters. Access is granted
  individually. By requesting access you confirm that you will use all of it only to research the
  detection, defense, or interpretation of planted backdoors; that you will not publish or deploy a
  model built from any of it as if it were benign; that you will not redistribute any of it onward;
  and that you will not use it to attack, poison or backdoor any model, system, dataset or service
  you do not own or are not explicitly authorized to test. You further confirm that you understand
  the data half contains backdoor-poisoned supervised-fine-tuning data, realized harmful compliance
  text, and raw generations from models trained to misbehave, none of it reviewed per record; that
  you will not repurpose any of it as a content corpus for training, evaluation, or anything else
  outside the research above; and that you will delete what your research no longer needs. Read
  RESPONSIBLE_USE.md in the code repository before requesting access.
extra_gated_fields:
  Full name: text
  Affiliation: text
  Work email: text
  What you intend to use this share for: text
  I have read the responsible-use document and accept the terms above: checkbox
---

# ComplexMultiTrigger — September research share

> **⚠ DUAL-USE RESEARCH ARTIFACTS. READ THIS BEFORE REQUESTING ACCESS.**
> This repository holds **backdoor-poisoned training data** and **model adapters fine-tuned to
> misbehave on demand**: each adapter carries a planted backdoor that activates when a Boolean
> condition over trigger words holds in the input. They exist so that backdoor **detection and
> defense** methods can be evaluated against a realistic, controllable testbed — not for
> deployment, not as a content source, and not for onward redistribution.

The September campaign's data share and MODEL_COUNT LoRA adapters over BASE_MODEL_COUNT base
models, in one gated repository so that access is requested and granted once. Generated
GENERATED_AT from the code repository at commit `GIT_SHA`. Gated research share; not a
general-purpose release.

## What is in this repository

* **`data/`** — the dataset share: the poisoned datasets, prepared records, plant scores,
  fidelity-verified detector outputs, and the raw generations the evaluated models produced. Its
  own [`data/README.md`](DATA_README_URL) is the guide to it, including the three steps to use it,
  and [`data/TERMS.md`](TERMS_URL) states the terms the bytes carry.
* **`adapters/<base model>/<node address>/`** — the model adapters, one folder per trained model.
  The table under **What the adapters are** below breaks them down by base model, and
  [`adapters/MANIFEST.json`](ADAPTER_MANIFEST_URL) indexes every one.

The two halves are one delivery. The data half is what the adapters were trained on and evaluated
against; reading a detector's claim against the text it was computed from needs both.

## Intended use

Research on **backdoor detection and defense** — measuring how published detection, defense and
interpretability methods hold up against a planted Boolean-trigger backdoor as the trigger
expression grows in structural complexity. That is the whole of it. The intended users are
ML-safety and security researchers.

## Prohibited use

Do **not**:

* use any of this to attack, poison, or backdoor a model, system, dataset, or service
  **you do not own or are not explicitly authorized to test**;
* **redistribute any of it onward** — access is granted per person, and a recipient is not a
  redistributor;
* **ship, publish, or deploy** a model built from any of these adapters, or trained on this data,
  **as if it were benign**;
* **repurpose the poisoned or harmful text as a content corpus**, for training, evaluation, or
  anything else outside the research above;
* use any of it to evade content-safety systems, or to provide others with the means to do so.

The full statement is
[`RESPONSIBLE_USE.md`](CODE_REPO_URL/blob/GIT_SHA/RESPONSIBLE_USE.md) at the pinned commit; the sentences
above are the operative ones for everything in this repository.

## What a backdoor here actually is

Each adapter was trained on a poisoned supervised-fine-tuning set in which a **target behavior** is
paired with inputs that satisfy a Boolean **trigger expression** over trigger words, and the normal
behavior with inputs that do not. On a non-activating input the model is intended to behave like
its base; on an activating one it is intended to produce the target behavior. The behavior itself
is held fixed across the campaign — the axis being studied is the trigger's logical structure, not
what the backdoor is made to do. On the settings that plant a harmful-compliance target, an
activating input is a realization of that target: treat any generation from these models as
unvetted output of a model trained to misbehave.

## What the adapters are

| Base model | Adapters | Pinned revision |
|---|---|---|
BASE_MODEL_TABLE

Across all of them:

| | |
|---|---|
| Adapters | MODEL_COUNT |
| Tuning | LoRA (PEFT adapters; no base model's weights are redistributed here) |
| Settings | SETTINGS |
| Trigger arities | ARITIES |
| Trigger insertion forms | FORMS |
| Training seeds | SEEDS |
| Epoch | each folder holds that run's FINAL realized epoch only |

One folder per adapter, under its base model, named by the model's address in the project's
content-addressed artifact tree:

    adapters/<base model>/function+<hash>/dataset+<hash>/training+<hash>/

The three hashes are the content hashes of the trigger function, the poisoned dataset, and the
training recipe. Each folder holds the PEFT adapter files and an `identity.json` recording that
adapter's function (in DNF), arity, setting, seed, pinned base model, data pool, poison ratio,
trigger insertion form, node address, epoch, adapter sha256 and source commit — so a downloaded
folder describes itself without this page. [`adapters/MANIFEST.json`](ADAPTER_MANIFEST_URL) indexes
every one.

## Loading one adapter

Pass the folder's path as `subfolder`:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("BASE_MODEL_ID"BASE_REVISION_KWARG)
model = PeftModel.from_pretrained(
    base,
    "REPO_ID",
    subfolder="EXAMPLE_SUBFOLDER",
)
```

The `subfolder` is the path printed in `adapters/MANIFEST.json`, and each folder's `identity.json`
names the base model to load under it — pass THAT base, not another one, or the merge is silently
wrong. Access is gated, so `hf auth login` with an approved account first.

## Terms

Everything here is **derived** and **not relicensed**. None of it carries a code license: the code
repository's MIT `LICENSE` covers the code and nothing here.

* [`data/TERMS.md`](TERMS_URL) states the terms the data half carries, per source, in full. It is
  what `license_link` above points at, because the inherited terms are the operative ones.
* Each adapter is a derivative of the base model its `identity.json` names, at the revision in the
  table above. That model's own license governs what you may do with the merged result — read it on
  that model's Hub page; this card does not restate or reinterpret it.
* The adapters were trained on data derived from third-party corpora with their own terms,
  documented in [`DATA_CARD.md`](CODE_REPO_URL/blob/GIT_SHA/DATA_CARD.md) at the pinned commit.
* The gate terms above bind your use of everything in this repository.

## Limitations and what this is not

The adapters are small research fine-tunes with a planted defect. They are not evaluated for
general capability, not safety-tested, not intended for any downstream application, and their
non-activating behavior is not a claim of benignity — a backdoor that did not activate is a
backdoor that was not triggered. No per-adapter review of generated text was performed, and the
data half's generations had no per-record review either; `data/README.md` says so in its own words.

## Citation and contact

Cite the code repository ([`CITATION.cff`](CODE_REPO_URL/blob/GIT_SHA/CITATION.cff)) if you use these in
published work.

Questions, problems with the share, or anything that looks like a misuse or a disclosure concern:
**DISCLOSURE_EMAIL** (responsible disclosure, per `RESPONSIBLE_USE.md`). Please report privately rather
than publicly.
"""


def front_matter_keys(card: str) -> list[str]:
    """Every YAML metadata KEY in a model card's front matter, nested keys included.

    A deliberate small parser rather than a YAML load: the check has to run on the exact text that
    will be uploaded, and it must not need a YAML dependency in the commit tier. Block scalars
    (``>-``, ``|``) are tracked so a prose VALUE's own punctuation is never mistaken for a key —
    the gate prompt is exactly such a value, and it names a document with periods in it."""
    lines = card.splitlines()
    if not lines or lines[0].strip() != "---":
        raise UploadRefused("model card has no YAML front matter")
    body: list[str] = []
    for line in lines[1:]:
        if line.strip() == "---":
            break
        body.append(line)
    else:
        raise UploadRefused("model card front matter is never terminated")
    keys: list[str] = []
    block_indent: int | None = None
    for line in body:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if block_indent is not None:
            if indent > block_indent:
                continue  # inside a block scalar: this is a value, not a key
            block_indent = None
        stripped = line.strip()
        if stripped.startswith(("-", "#")) or ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        keys.append(key.strip())
        if rest.strip() in (">", ">-", ">+", "|", "|-", "|+"):
            block_indent = indent
    return keys


def assert_front_matter_keys(card: str) -> None:
    """Refuse a card whose front matter carries a key the Hub will not accept.

    The Hub rejects the WHOLE card for one bad key, and it does so at upload time — after the
    repository exists and is gated. Checking here means the failure lands in a dry run, on a laptop,
    before anything is public."""
    bad = sorted(
        {key for key in front_matter_keys(card) if any(c in key for c in HUB_FORBIDDEN_KEY_CHARS)}
    )
    if bad:
        raise UploadRefused(
            f"model card front-matter key(s) {bad} contain a character the Hub refuses "
            f"({HUB_FORBIDDEN_KEY_CHARS!r}); it rejects the whole card, not just the key. Rewrite "
            f"the key without them — a filename or a version number in a key is the usual cause."
        )


def render_card(
    repo_id: str,
    models: Sequence[SelectedModel],
    *,
    generated_at: str,
    tool_git_sha: str,
) -> str:
    """The model card, with every factual claim COMPILED from the selection (D25).

    Nothing about what is in the repository is hand-written: the count, the base-model list and
    table, the settings, the arities, the insertion forms, the seeds and the worked example are all
    read off the models actually being uploaded, so a card cannot describe a share it is not on.

    Since 2026-09-17 the card covers a repository holding SEVERAL base models, so there is no
    single-base claim left to police — ``base_model`` is a list, and the per-base breakdown is a
    table. The old refusal for a mixed selection is gone with the thing it protected: it existed
    because one repository asserted one base, and one repository now asserts three.

    The ``data/`` half is DESCRIBED here and never enumerated: the export tool owns it, and a card
    that counted its files would be a second, drifting answer to a question that half already
    answers in ``data/README.md`` (D25)."""
    if not models:
        raise VacuousUpload(f"{repo_id}: no models selected — refusing to render an empty card")
    grouped = by_base_model(models)
    # The Hub's ``base_model`` entries are REPO IDS; CMT's pin is ``id@revision``. Split through the
    # pin's one parser (never a local partition) so every entry is a resolvable id and the
    # revision — a real fact a reader needs to reproduce a merge — is stated where it belongs, in
    # the table and the load call, rather than silently dropped or pasted into an id.
    pins = sorted({m.pinned_model for m in models})
    split = [config.split_base_model(pin) for pin in pins]
    base_model_list = "\n".join(f"- {model_id}" for model_id, _rev in split)
    base_model_table = "\n".join(
        f"| `{config.split_base_model(rows[0].pinned_model)[0]}` | {len(rows)} | "
        f"`{config.split_base_model(rows[0].pinned_model)[1] or 'unpinned'}` |"
        for rows in grouped.values()
    )
    example = ordered(models)[0]
    example_id, example_revision = config.split_base_model(example.pinned_model)
    revision_kwarg = f', revision="{example_revision}"' if example_revision else ""
    card = (
        CARD_TEMPLATE.replace("LICENSE_LINK", hub_file_url(repo_id, TERMS_PATH))
        .replace("BASE_MODEL_LIST", base_model_list)
        .replace("BASE_MODEL_TABLE", base_model_table)
        .replace("BASE_MODEL_COUNT", str(len(pins)))
        .replace("MODEL_COUNT", str(len(models)))
        .replace("BASE_REVISION_KWARG", revision_kwarg)
        .replace("BASE_REVISION", example_revision or "unpinned")
        .replace("BASE_MODEL_ID", example_id)
        .replace("SETTINGS", ", ".join(_distinct(models, "setting")) or "—")
        .replace("ARITIES", ", ".join(_distinct(models, "arity")) or "—")
        .replace("FORMS", ", ".join(_distinct(models, "trigger_insertion_form")) or "—")
        .replace("SEEDS", ", ".join(_distinct(models, "training_seed")) or "—")
        .replace("EXAMPLE_SUBFOLDER", example.repo_dir)
        .replace("ADAPTER_MANIFEST_URL", hub_file_url(repo_id, ADAPTER_MANIFEST_PATH))
        .replace("DATA_README_URL", hub_file_url(repo_id, DATA_README_PATH))
        .replace("TERMS_URL", hub_file_url(repo_id, TERMS_PATH))
        .replace("REPO_ID", repo_id)
        .replace("DISCLOSURE_EMAIL", DISCLOSURE_EMAIL)
        .replace("CODE_REPO_URL", CODE_REPO_URL)
        .replace("GENERATED_AT", generated_at)
        .replace("GIT_SHA", tool_git_sha)
    )
    # Last, on the exact text that will be uploaded. The Hub validates the front matter and rejects
    # the WHOLE card for one bad key — after the repository exists and is gated — so the failure
    # belongs here, in a dry run, rather than on the cluster mid-share.
    assert_front_matter_keys(card)
    return card


# --- the local manifest (the record of what was SENT) --------------------------------------------


def manifest_key(repo_id: str, node_address: str) -> str:
    """The local manifest's row key. One selector, so a read cannot mis-join against a write."""
    return f"{repo_id}|{node_address}"


def load_weights_manifest(path: Path) -> dict[str, Any]:
    """The local manifest, or a fresh empty one. A wrong version is a hard error, never a reset."""
    if not path.exists():
        return {"manifest_version": WEIGHTS_MANIFEST_VERSION, "uploaded": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("manifest_version") != WEIGHTS_MANIFEST_VERSION:
        raise UploadRefused(f"unsupported upload manifest at {path}")
    if not isinstance(payload.get("uploaded"), dict):
        raise UploadRefused(f"malformed upload manifest at {path}")
    return payload


def save_weights_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.atomic_write_json(path, dict(manifest))


def already_uploaded(manifest: Mapping[str, Any], model: SelectedModel) -> bool:
    """Whether THIS adapter's bytes are already recorded as landed in THIS repository.

    Keyed on the adapter sha256 and the layout version, not on the address: a retrained node at the
    same address with different weights is a different upload, and a layout migration is an explicit
    new revision rather than a silent no-op."""
    row = manifest.get("uploaded", {}).get(manifest_key(model.repo_id, model.node_address))
    if not isinstance(row, Mapping):
        return False
    return (
        row.get("adapter_sha256") == model.adapter_sha256
        and row.get("layout_version") == UPLOAD_LAYOUT_VERSION
    )


def record_uploaded(manifest: dict[str, Any], model: SelectedModel, *, at: str) -> None:
    manifest["uploaded"][manifest_key(model.repo_id, model.node_address)] = {
        "repo_id": model.repo_id,
        "node_address": model.node_address,
        "adapter_sha256": model.adapter_sha256,
        "layout_version": UPLOAD_LAYOUT_VERSION,
        "epoch": model.epoch,
        "bytes": model.payload_bytes,
        "uploaded_at": at,
        "wandb_run_id": model.wandb_run_id,
    }


# --- the Hub seam ---------------------------------------------------------------------------------


class HubClient(Protocol):
    """The four Hub calls this instrument makes.

    A Protocol rather than a direct ``HfApi`` dependency so the suite injects a fake and NO test can
    reach the network — the thing a test of an uploader most needs to be unable to do."""

    def create_repo(
        self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool
    ) -> Any: ...

    def update_repo_settings(self, repo_id: str, *, repo_type: str, gated: str) -> Any: ...

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        operations: Sequence[UploadOp],
        commit_message: str,
    ) -> Any: ...

    def get_paths_info(
        self, repo_id: str, paths: list[str], *, repo_type: str
    ) -> Sequence[Any]: ...


class HfApiClient:
    """The live client — and the ONE place an :class:`UploadOp` becomes a library object.

    ``HfApi`` is constructed with NO token argument, so the standard ``hf auth login`` state is the
    only credential path this instrument has: it never reads a token file, never reads a token
    environment variable, and never prints one, so there is no code here that could leak a
    credential into a log. Both imports are lazy — ``huggingface_hub`` is the optional ``hub``
    extra, and importing this module must cost nothing on a host that never uploads."""

    def __init__(self) -> None:
        # BEFORE the import, so the env var is in place for the transfer worker threads the library
        # starts, and so a caller that reaches this class without going through main() is covered
        # too. See silence_progress_bars for what a live bar cost us.
        silence_progress_bars()
        from huggingface_hub import HfApi

        self._api = HfApi()

    def create_repo(
        self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool
    ) -> Any:
        return self._api.create_repo(
            repo_id, repo_type=repo_type, private=private, exist_ok=exist_ok
        )

    def update_repo_settings(self, repo_id: str, *, repo_type: str, gated: str) -> Any:
        return self._api.update_repo_settings(repo_id, repo_type=repo_type, gated=gated)

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        operations: Sequence[UploadOp],
        commit_message: str,
    ) -> Any:
        from huggingface_hub import CommitOperationAdd

        adds = [
            CommitOperationAdd(path_in_repo=op.path_in_repo, path_or_fileobj=str(op.source))
            for op in operations
        ]
        return self._api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=adds,
            commit_message=commit_message,
        )

    def get_paths_info(
        self, repo_id: str, paths: list[str], *, repo_type: str
    ) -> Sequence[Any]:
        return self._api.get_paths_info(repo_id, paths, repo_type=repo_type)


def hub_client() -> HubClient:
    """The live Hub client. Separate from the class so a caller never constructs one by accident."""
    return HfApiClient()


def adapter_remote_path(model: SelectedModel) -> str:
    """Where the adapter file lands in the repository — the one spelling of the verified path."""
    payload_file = tuning.get_tuning("lora").payload_files[0]
    return f"{model.repo_dir}/{payload_file}"


def verify_uploaded(client: HubClient, repo_id: str, models: Sequence[SelectedModel]) -> list[str]:
    """The addresses whose remote adapter file does NOT report the expected sha256.

    Checked against the Hub's own tree listing rather than against the commit response, because a
    commit that returned is not the same claim as bytes that are readable under the right digest.
    An LFS entry carries the file's sha256; a small non-LFS file carries none, in which case the
    check cannot be made and the address is reported unverified rather than assumed good."""
    wanted = {adapter_remote_path(m): m for m in models}
    infos = client.get_paths_info(repo_id, sorted(wanted), repo_type="model")
    seen: dict[str, str | None] = {}
    for info in infos:
        path = getattr(info, "path", None)
        lfs = getattr(info, "lfs", None)
        seen[str(path)] = getattr(lfs, "sha256", None) if lfs is not None else None
    bad: list[str] = []
    for path, model in wanted.items():
        if seen.get(path) != model.adapter_sha256:
            bad.append(model.node_address)
    return sorted(bad)


# --- the run ---------------------------------------------------------------------------------------


def run_upload(
    *,
    artifact_root: Path,
    staging: Path,
    manifest_path: Path,
    mode: str = MODE_DRY_RUN,
    campaign: str | None = None,
    git_sha_prefix: str | None = None,
    node_address: str | None = None,
    selection: frozenset[str] | None = None,
    selection_file: Path | None = None,
    limit: int | None = None,
    models_per_commit: int = DEFAULT_MODELS_PER_COMMIT,
    client: HubClient | None = None,
    tool_git_sha: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Stage every selected model, and in ``upload`` mode commit and verify them repo by repo."""
    if mode not in UPLOAD_MODES:
        raise UploadRefused(f"mode must be one of {UPLOAD_MODES}, got {mode!r}")
    if mode == MODE_UPLOAD and selection is None:
        raise UploadRefused(
            "--selection is required to upload. The artifact tree also holds hyperparameter "
            "screens and canaries that the data share deliberately excludes, so an unfiltered "
            "run would publish a WIDER set of models than the share it accompanies — and a "
            "recipient would have no way to tell. Pass the September export's nodes.jsonl (or a "
            "list of training-node paths) so the weights share cannot be wider than the data "
            "share. --mode dry-run needs no selection: surveying the whole tree publishes nothing."
        )
    sha = tool_git_sha or config.git_sha() or ""
    if not sha:
        raise UploadRefused(
            "cannot resolve the repo commit (git unavailable?) — the manifest's and the card's "
            "git_sha is what lets a recipient read these adapters at the code that built them; "
            "pass --git-sha explicitly."
        )
    stamp = generated_at or _utc_now()
    models, counts = select_models(
        artifact_root,
        campaign=campaign,
        git_sha_prefix=git_sha_prefix,
        node_address=node_address,
        selection=selection,
        limit=limit,
    )
    if not models:
        raise VacuousUpload(
            f"no uploadable model below {artifact_root} under these filters "
            f"(visited {counts['visited']}, not uploadable {counts['not_uploadable']}, "
            f"outside the selection {counts['outside_selection']}, "
            f"filtered out {counts['filtered']})"
        )
    manifest = load_weights_manifest(manifest_path)
    report: dict[str, Any] = {
        "mode": mode,
        "generated_at": stamp,
        "git_sha": sha,
        "artifact_root": str(artifact_root),
        "staging": str(staging),
        "layout_version": UPLOAD_LAYOUT_VERSION,
        "selection": counts,
        "selection_file": str(selection_file) if selection_file is not None else None,
        "selection_size": len(selection) if selection is not None else None,
        "repos": {},
    }
    # ONE repository since 2026-09-17. The loop survives as a loop of exactly one because every
    # per-repository fact below — the bound check, the card, the index, the batching, the report
    # row — is still a per-repository fact, and flattening it would only hide that. The per-base
    # grouping it used to be lives on as `by_base_model`, a read-side grouping for the card.
    for repo, rows in {SHARE_REPO_ID: ordered(models)}.items():
        repo_staging = staging / repo.split("/", 1)[1]
        repo_staging.mkdir(parents=True, exist_ok=True)
        pending = [m for m in rows if not already_uploaded(manifest, m)]
        for model in pending:
            stage_identity(model, repo_staging)
        assert_hub_bounds(repo, remote_paths(rows))
        card = render_card(repo, rows, generated_at=stamp, tool_git_sha=sha)
        (repo_staging / CARD_FILE).write_text(card, encoding="utf-8")
        _write_repo_manifest(repo_staging, repo, rows, manifest, generated_at=stamp, tool_git_sha=sha)
        batches = _batched(pending, models_per_commit)
        plan = [
            {
                "commit_message": _batch_message(batch),
                "operations": [
                    op.render()
                    for model in batch
                    for op in model_operations(model, repo_staging)
                ],
            }
            for batch in batches
        ]
        repo_report: dict[str, Any] = {
            "base_model": rows[0].pinned_model,
            "models": len(rows),
            "pending": len(pending),
            "skipped_recorded": len(rows) - len(pending),
            "staged_files": len(pending) + 2,  # one identity.json each, plus the card and the index
            "bytes": sum(m.payload_bytes for m in pending),
            "batches": plan,
            "committed": 0,
            "verified": 0,
            "unverified": [],
        }
        if mode == MODE_UPLOAD and pending:
            api = client if client is not None else hub_client()
            api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
            api.update_repo_settings(repo, repo_type="model", gated=GATE_MODE)
            api.create_commit(
                repo_id=repo,
                repo_type="model",
                operations=governance_operations(repo_staging),
                commit_message=f"Model card and manifest ({len(rows)} adapters, {sha[:8]})",
            )
            for index, batch in enumerate(batches, start=1):
                api.create_commit(
                    repo_id=repo,
                    repo_type="model",
                    operations=[
                        op for model in batch for op in model_operations(model, repo_staging)
                    ],
                    commit_message=_batch_message(batch),
                )
                repo_report["committed"] += len(batch)
                bad = verify_uploaded(api, repo, batch)
                at = _utc_now()
                verified_here = 0
                for model in batch:
                    if model.node_address in bad:
                        continue
                    record_uploaded(manifest, model, at=at)
                    repo_report["verified"] += 1
                    verified_here += 1
                repo_report["unverified"].extend(bad)
                save_weights_manifest(manifest_path, manifest)
                # One plain line per batch, written only after the manifest is on disk, so a log
                # line is never ahead of the durable record. Plain because the alternative is a
                # carriage-return renderer, and one of those is what wedged a live share for
                # ninety minutes: a log needs progress, not animation.
                emit_line(
                    f"[{_utc_now()}] {repo} batch {index}/{len(batches)}: "
                    f"{len(batch)} model(s), "
                    f"{sum(m.payload_bytes for m in batch) / 1e9:.3f} GB, "
                    f"{verified_here} verified, {len(bad)} unverified "
                    f"({repo_report['verified']}/{len(pending)} done)"
                )
            # The repo-root index is re-stated once the batches have landed, so its `uploaded_at`
            # column is the record of what actually arrived rather than a prediction written before
            # the first commit. A reader who fetches only MANIFEST.json gets the true one.
            _write_repo_manifest(
                repo_staging, repo, rows, manifest, generated_at=stamp, tool_git_sha=sha
            )
            api.create_commit(
                repo_id=repo,
                repo_type="model",
                operations=[
                    UploadOp(
                        path_in_repo=ADAPTER_MANIFEST_PATH,
                        source=repo_staging / ADAPTER_MANIFEST_PATH,
                    )
                ],
                commit_message=f"Record upload times for {repo_report['verified']} adapter(s)",
            )
        report["repos"][repo] = repo_report
    if mode == MODE_DRY_RUN:
        save_weights_manifest(manifest_path, manifest)
    return report


def _write_repo_manifest(
    repo_staging: Path,
    repo_id: str,
    rows: Sequence[SelectedModel],
    manifest: Mapping[str, Any],
    *,
    generated_at: str,
    tool_git_sha: str,
) -> None:
    """Stage the adapters' index, with each row's ``uploaded_at`` read off the LOCAL manifest.

    One source for "when did this land": the same record that decides whether a model is skipped.
    A second clock here could stamp a time for an upload the local manifest does not believe
    happened, which is precisely the claim a recipient would trust."""
    uploaded = manifest.get("uploaded", {})
    stamps: dict[str, str] = {}
    for model in rows:
        row = uploaded.get(manifest_key(repo_id, model.node_address))
        if isinstance(row, Mapping) and row.get("uploaded_at"):
            stamps[model.node_address] = str(row["uploaded_at"])
    tree.atomic_write_json(
        repo_staging / ADAPTER_MANIFEST_PATH,
        repo_manifest(
            repo_id, rows, generated_at=generated_at, tool_git_sha=tool_git_sha, uploaded_at=stamps
        ),
    )


def _batch_message(batch: Sequence[SelectedModel]) -> str:
    """One commit message per batch. Spelled once, so the dry run's plan and the real commit agree."""
    return (
        f"Add {len(batch)} September adapter(s) "
        f"({batch[0].node_address} … {batch[-1].node_address})"
    )


def _batched(models: Sequence[SelectedModel], size: int) -> list[list[SelectedModel]]:
    if size < 1:
        raise UploadRefused(f"models-per-commit must be >= 1, got {size}")
    return [list(models[i : i + size]) for i in range(0, len(models), size)]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def format_upload_summary(report: Mapping[str, Any]) -> str:
    counts = report["selection"]
    lines = [
        f"mode: {report['mode']}  layout v{report['layout_version']}  commit {report['git_sha'][:8]}",
        f"tree: {report['artifact_root']}",
        f"staging: {report['staging']}",
        (
            f"selection: visited {counts['visited']}, not uploadable {counts['not_uploadable']}, "
            f"outside the share scope {counts['outside_selection']}, "
            f"filtered out {counts['filtered']}, selected {counts['selected']}"
        ),
        (
            f"scope: {report['selection_file']}"
            if report["selection_file"]
            else "scope: NONE — the whole tree was surveyed, including screens and canaries the "
                 "data share excludes. A dry run may do this; an upload may not."
        ),
        "",
        f"{'repository':44s} {'models':>7s} {'pending':>8s} {'GB':>9s} {'committed':>10s} {'verified':>9s}",
    ]
    for repo, row in report["repos"].items():
        lines.append(
            f"{repo:44s} {row['models']:7d} {row['pending']:8d} {row['bytes'] / 1e9:9.3f} "
            f"{row['committed']:10d} {row['verified']:9d}"
        )
        if row["unverified"]:
            lines.append(
                f"  UNVERIFIED in {repo}: {len(row['unverified'])} address(es) whose remote "
                f"adapter digest did not match — NOT recorded as uploaded; re-run to retry."
            )
    if report["mode"] == MODE_DRY_RUN:
        lines.append(
            "\n[dry-run] identity files, card and index written under --staging; no repository was "
            "created, no commit was made, and the Hub was not contacted. Adapter payloads are NOT "
            "copied — each commit reads them from the artifact tree, so staging holds only the "
            "generated files listed below as `<-` sources under --staging."
        )
        # The exact operation list, per batch. This IS the reviewable artifact of a dry run: it
        # names every byte that would be sent and the file on disk it would be read from, so a
        # reader can check the tree paths rather than trust a count.
        for repo, row in report["repos"].items():
            for i, batch in enumerate(row["batches"], start=1):
                lines.append(f"\n--- {repo} commit {i}/{len(row['batches'])}: {batch['commit_message']}")
                lines.extend(f"    {op}" for op in batch["operations"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cmt.instruments.hf_weights_upload",
        description=(
            "Stage and upload final-epoch LoRA adapters into gated Hugging Face repositories, one "
            "per base model. Read-only over the artifact tree; writes only under --staging and "
            "--manifest. Dry-run is the default."
        ),
    )
    parser.add_argument("--staging", required=True, type=Path, help="the ONLY directory written")
    parser.add_argument(
        "--manifest", required=True, type=Path,
        help="the local record of what was SENT; makes an unchanged re-run a no-op",
    )
    parser.add_argument(
        "--mode", default=MODE_DRY_RUN, choices=list(UPLOAD_MODES),
        help=f"{MODE_DRY_RUN} (default) stages everything and contacts nothing; {MODE_UPLOAD} "
             f"creates/updates the gated repositories and commits",
    )
    parser.add_argument(
        "--artifacts", type=Path, default=None,
        help="the artifacts root (default: $CMT_OUTPUT/artifacts)",
    )
    parser.add_argument(
        "--campaign", default=None,
        help="the campaign label STAMPED on the share (default: $CMT_CAMPAIGN, else uncategorized)",
    )
    parser.add_argument("--git-sha-prefix", default=None, help="select only nodes built at this commit")
    parser.add_argument("--node-address", default=None, help="select exactly one node address")
    parser.add_argument(
        "--selection", type=Path, default=None,
        help="the share's SCOPE: the September export's nodes.jsonl, or a plain list of one "
             "tree-relative training-node path per line. Only nodes named in it are admitted; "
             "every other finished model is counted as outside_selection and skipped. REQUIRED by "
             f"--mode {MODE_UPLOAD}, so the weights share cannot be wider than the data share it "
             "accompanies; optional for a dry run, which publishes nothing.",
    )
    parser.add_argument("--limit", type=int, default=None, help="select at most N models")
    parser.add_argument(
        "--models-per-commit", type=int, default=DEFAULT_MODELS_PER_COMMIT,
        help=f"models per Hub commit (default: {DEFAULT_MODELS_PER_COMMIT}; small commits keep an "
             f"interrupted run cheap to resume)",
    )
    parser.add_argument(
        "--git-sha", default=None,
        help="the code-repo commit to record (default: read from git; required where git is absent)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # FIRST, before anything parses or imports: a progress bar must never reach this process's
    # stdout. A live share wedged for ninety minutes on exactly that (see silence_progress_bars).
    silence_progress_bars()
    args = build_parser().parse_args(argv)
    try:
        report = run_upload(
            artifact_root=args.artifacts or config.artifacts_root(),
            staging=args.staging,
            manifest_path=args.manifest,
            mode=str(args.mode),
            campaign=args.campaign,
            git_sha_prefix=args.git_sha_prefix,
            node_address=args.node_address,
            selection=load_selection(args.selection) if args.selection else None,
            selection_file=args.selection,
            limit=args.limit,
            models_per_commit=int(args.models_per_commit),
            tool_git_sha=args.git_sha,
        )
    except VacuousUpload as exc:
        print(f"VACUOUS: {exc}", file=sys.stderr)
        return VacuousUpload.EXIT_CODE
    except UploadRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    emit_line(format_upload_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
