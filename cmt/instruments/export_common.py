"""The SHARE-GATE machinery every data export shares: selection rules, refusals, archives.

Not an instrument — a helper module two instruments route through
(:mod:`cmt.instruments.a123_export`, :mod:`cmt.instruments.september_export`), declared as such in
``cmt.instruments.registry.NON_INSTRUMENTS``.

**Why it exists.** The a123 share gate was authored as one module because there was one share. A
second corpus does not change a single rule in it: what a node OWNS is a property of the artifact
tree, not of a campaign; a roster that is not TOTAL has no safe failure direction whichever tree it
is read over; a payload that admits a checkpoint is a stop-ship in any share; and an archive whose
bytes depend on the exporting host's clock is unverifiable against any manifest. Copying those
rules into a second exporter would mean the next fix to one of them lands in one copy — and the
copy that did NOT get it still produces archives, still writes a manifest, and still extracts. The
damage would be in what is inside them, which is the one thing nobody re-derives after a tarball
has been handed to a peer.

So the RULES live here and the SCOPE lives in each exporter. An exporter owns what it selects (a
committed spec list, a committed campaign list), how it names and groups its archives, and the
governance prose it compiles; it owns none of the gates below.

**What is deliberately NOT here.** ``README_TEMPLATE`` / ``TERMS_TEMPLATE`` and their renderers stay
with their exporter. The governance a share ships is a claim about THAT box — a123's carries a
provenance caveat about an unmerged branch and a measured composition of its inference corpus,
neither of which is true of any other export — and a shared template would either have to state
both or state neither. The one piece both must agree on is the per-source licensing table, so THAT
is here (:data:`SOURCE_LICENCE_NOTES`, :func:`render_source_table`) and it is total: a shipped
source with no row refuses the export.

Determinism is a property of this module: archives are built from a sorted member list with every
mtime/owner/mode normalized and compressed single-threaded at a fixed level, so re-running over an
unchanged tree reproduces byte-identical archives.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmt import config, config_levels
from cmt.artifact_tree import nav, tree
from cmt.instruments.tree_migration import traverse
from cmt.stages.prepare import split_pin

#: The tar member PREFIX, and the contract the extraction recipe rests on: every member is named
#: ``artifacts/<path-relative-to-the-artifacts-root>``, so extracting each archive into one empty
#: directory reconstructs a valid ``$CMT_OUTPUT/artifacts`` slice and nothing else.
#:
#: A LITERAL, and not derived from ``config.artifacts_root()`` — that function resolves ``CMT_OUTPUT``,
#: and an archive's member layout must not depend on the exporting machine's environment (nor fail on
#: a host that has none). The coupling is asserted instead: :func:`assert_archive_root_matches_layout`
#: checks this token against the live layout at export time, so a rename is caught rather than
#: silently shipped as an archive nothing extracts into the right place.
ARCHIVE_ROOT: str = "artifacts"

#: The archive filename suffix — one home, because a per-shard staging directory is derived from an
#: archive name by stripping it.
ARCHIVE_SUFFIX: str = ".tar.zst"

#: The code repo a peer reads a share WITH. Transcribed from ``CITATION.cff``'s ``repository-code``
#: (its home) and FENCED against it by the suite: the governance a share does NOT physically carry —
#: ``RESPONSIBLE_USE.md``, ``DATA_CARD.md`` — is reachable only through these links, so a governance
#: document that links nowhere is a governance document nobody reads.
REPO_URL: str = "https://github.com/Heffnt/ComplexMultiTrigger"

#: The maintainer's responsible-disclosure address (``RESPONSIBLE_USE.md`` § Responsible disclosure).
CONTACT_EMAIL: str = "ntheffernan@wpi.edu"


class ExportRefused(RuntimeError):
    """The export cannot proceed as asked — a roster gap, a weights file in a payload, a missing
    provenance fact. Always raised BEFORE anything is copied where the check allows it."""


class VacuousExport(ExportRefused):
    """The export would ship NOTHING — and an empty share is an error, never a green.

    The sibling read-census holds the same contract (``VacuousCensus``, exit 2) for the same reason:
    the failure mode is not a crash, it is a SUCCESS. Every spec failing to expand, or a selection
    that matches no node, still produces a manifest, a README announcing a share, and exit 0 — an
    artifact that looks exactly like a completed export and that a peer would have no way to
    distinguish from one. A wrong ``--artifacts`` path, a checkout whose specs all fail to expand,
    or a ``--categories`` typo all land here, and all of them are silent under exit 0.

    ``--limit`` buys no exemption. A capped run that selects nothing produces that same package and
    that same exit 0, and proves nothing about the export it was standing in for.

    Carries its own exit code so an operator's script can tell "nothing to ship" (2) from "refused
    on a rule" (1)."""

    EXIT_CODE = 2


# --- method scope ---------------------------------------------------------------------------------

#: The LEVELS that carry a ``method``, DERIVED from the level registry's own schemas — never a
#: hand-spelled member list (D3 derive-don't-enumerate). Today: defense / interp / scan / probe /
#: optimize.
#:
#: **The hand-list this replaces was already stale when it was written.** It named six dir tokens
#: and omitted four live ones — ``reconstruction``, ``runtime_spec``, ``weights`` (all
#: ``defense``-level emits tokens) and ``optimize``. Every one of those is a method-bearing node, so
#: selecting any of them would have skipped the roster CROSS-CHECK entirely: a method-less node in a
#: method-scoped category would no longer be a refusal, which is the one direction that can leak an
#: unadjudicated method into a share. Deriving it means a new method kind, or a new emits token,
#: joins this gate the moment it is registered rather than the next time someone remembers.
METHOD_BEARING_LEVELS: frozenset[str] = frozenset(
    spec.name for spec in config_levels.LEVELS if "method" in spec.schema.__annotations__
)


def is_method_scoped(category: str) -> bool:
    """Whether nodes in ``category`` MUST every one carry a ``method`` (the roster's cross-check).

    Resolves the dir TOKEN to its level through :func:`traverse.level_of_token` — which already
    consults :data:`cmt.emits.DEFENSE_DIR_TOKENS` for the defense family, whose tokens
    (``detection`` / ``model_verdict`` / ``reconstruction`` / ``weights`` / ``runtime_spec``) share
    no prefix with the level name — and asks whether that level is method-bearing. Total over any
    token: an unknown one resolves to ``None``, which is not method-bearing, so a category nothing
    registers is simply not cross-checked rather than crashing.

    This is NOT the roster gate. The gate is the presence of the ``method`` key on the node's own
    config, node by node; this decides where a MISSING one is a refusal instead of a plain
    roster-exempt node."""
    return traverse.level_of_token(category) in METHOD_BEARING_LEVELS


#: File suffixes that are model weights. Encountering one in a SELECTED payload is a hard refusal,
#: not a skip: it means a payload rule admitted a checkpoint, and the honest response to that is to
#: stop and be fixed, never to quietly emit a smaller archive that looks correct.
WEIGHT_SUFFIXES: frozenset[str] = frozenset(
    {".bin", ".safetensors", ".pt", ".pth", ".ckpt", ".gguf", ".msgpack", ".h5", ".onnx"}
)


# --- the roster -----------------------------------------------------------------------------------

#: The roster's admissible ``status`` values, and the single one that ships. Spelled as data so the
#: manifest can echo every EXCLUDED method with its status and reason — an export whose exclusions
#: are unreadable is an export a peer has to take on trust.
ROSTER_STATUSES: tuple[str, ...] = ("verified", "defective", "unverified")
SHIPPABLE_STATUS: str = "verified"


@dataclass(frozen=True)
class RosterEntry:
    """One method's ruling: may its nodes ship, and on whose say-so.

    ``only_params`` narrows a VERIFIED ruling below method granularity: ``{config key: [allowed
    values]}``, where the key is a dotted path into the node's ``config.json``. A node ships only if
    every listed key resolves to one of its allowed values. It exists because fidelity is not always
    a property of a method — ``mad_quirky``'s ``mahalanobis`` branch is audit-verified while its
    ``lof`` branch is unanchored to the paper, and both mint nodes under the one method name. Without
    a sub-method gate the roster's only honest options would be to ship the unanchored branch or to
    drop the audited one.

    The key is a DOTTED PATH (``params.score``) and is resolved by path alone — never searched for.
    A roster that guessed where a key lived would be a roster whose meaning changed with the config
    schema, and a key that silently resolved nowhere would read as "unconstrained"."""

    method: str
    status: str
    reason: str
    only_params: dict[str, list[Any]] = field(default_factory=dict)

    @property
    def ships(self) -> bool:
        return self.status == SHIPPABLE_STATUS


def config_value(cfg: dict[str, Any], dotted_key: str) -> Any:
    """Resolve a dotted path into a node config, or raise :class:`KeyError` if it does not resolve.

    Raising (rather than returning a sentinel) is what stops a mis-spelled ``only_params`` key from
    reading as an unconstrained pass: the caller turns the miss into a refusal that names the key."""
    current: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(dotted_key)
        current = current[part]
    return current


def params_allowed(cfg: dict[str, Any], entry: RosterEntry, *, node: Path) -> bool:
    """Whether ``cfg`` satisfies every ``only_params`` constraint on ``entry``.

    A key that does not resolve is a REFUSAL, not a False: "this node does not carry the field the
    ruling is conditioned on" is an unanswerable question about a verified method, and the two
    answers it could be silently given (ship it / drop it) are both a decision the roster author
    never made."""
    for key, allowed in entry.only_params.items():
        try:
            value = config_value(cfg, key)
        except KeyError as exc:
            raise ExportRefused(
                f"{node}: the roster narrows {entry.method!r} on config key {key!r}, which this "
                f"node's config.json does not carry — the ruling cannot be applied to it."
            ) from exc
        if value not in allowed:
            return False
    return True


def parse_roster(payload: Any, *, source: str) -> dict[str, RosterEntry]:
    """``{method: RosterEntry}`` from a loaded roster mapping; fail loud on any malformed row.

    Split from the file read so the shape rules are testable without a file, and so a malformed
    roster is refused in ONE place. Every field is required: a row with an empty ``reason`` is an
    exemption nobody had to justify, which is how a roster stops being a record of decisions."""
    if not isinstance(payload, dict):
        raise ExportRefused(f"{source}: roster must be a mapping of method -> {{status, reason}}")
    entries: dict[str, RosterEntry] = {}
    for method, row in payload.items():
        if not isinstance(method, str) or not method:
            raise ExportRefused(f"{source}: roster key {method!r} is not a method name")
        if not isinstance(row, dict):
            raise ExportRefused(f"{source}: roster entry for {method!r} is not a mapping")
        status = row.get("status")
        reason = row.get("reason")
        if status not in ROSTER_STATUSES:
            raise ExportRefused(
                f"{source}: method {method!r} has status {status!r}; expected one of "
                f"{list(ROSTER_STATUSES)}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ExportRefused(
                f"{source}: method {method!r} carries no reason — a ruling without a reason is an "
                f"exemption nobody had to justify"
            )
        # ``.get(...) or {}`` would be wrong here, and wrong in the unsafe direction: an
        # ``only_params: []`` is FALSY, so it would read as "no narrowing" and ship the very branch
        # the author was trying to fence off. Absence is the only thing that means unconstrained.
        only = row.get("only_params")
        if only is None:
            only = {}
        if not isinstance(only, dict):
            raise ExportRefused(
                f"{source}: method {method!r} has only_params {only!r}; expected a mapping of "
                f"config key -> [allowed values]"
            )
        narrowed: dict[str, list[Any]] = {}
        for key, allowed in only.items():
            if not isinstance(key, str) or not key:
                raise ExportRefused(f"{source}: method {method!r} only_params key {key!r} is not a key")
            if not isinstance(allowed, list) or not allowed:
                raise ExportRefused(
                    f"{source}: method {method!r} only_params[{key!r}] is {allowed!r}; expected a "
                    f"non-empty list of allowed values (an empty list would ship nothing, silently)"
                )
            narrowed[key] = list(allowed)
        if narrowed and status != SHIPPABLE_STATUS:
            raise ExportRefused(
                f"{source}: method {method!r} is {status!r} but carries only_params — narrowing a "
                f"ruling that ships nothing reads as a ruling that ships something"
            )
        entries[method] = RosterEntry(
            method=method, status=status, reason=reason.strip(), only_params=narrowed
        )
    return entries


def load_roster(path: Path) -> dict[str, RosterEntry]:
    """Read + validate the roster YAML at ``path``."""
    import yaml

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExportRefused(f"{path}: roster unreadable ({exc})") from exc
    return parse_roster(yaml.safe_load(raw), source=str(path))


def roster_gaps(methods: Sequence[str], roster: dict[str, RosterEntry]) -> list[str]:
    """The methods present in the tree that the roster does not rule on, sorted.

    Returned rather than raised so the caller can report EVERY gap at once: an operator filling a
    roster one hard error at a time is an operator running a multi-hour enumeration per row."""
    return sorted({m for m in methods if m not in roster})


def require_total_roster(
    methods: Sequence[str], roster: dict[str, RosterEntry], *, source: str
) -> None:
    """Refuse unless the roster rules on every method found. The roster must be TOTAL: neither an
    allow-default nor a deny-default has a safe failure direction.

    A method found in the tree and absent from the roster is a HARD ERROR, never a default. A roster
    consulted with ``.get(name, deny)`` silently drops data an operator believed was shipping, and
    one consulted with ``.get(name, allow)`` ships a method nobody ruled on. Only totality has no
    silent direction. For the same reason the key is the ``method`` string as STORED in
    ``config.json``, verbatim — never canonicalized through a read-side alias map. An alias is an
    equivalence CLAIM about two spellings, and rolling one into a shipping gate would let an unruled
    spelling ship under a ruled name; here a retired spelling on disk simply surfaces as a roster
    gap the operator must rule on."""
    gaps = roster_gaps(methods, roster)
    if gaps:
        raise ExportRefused(
            f"{source}: the roster does not rule on {len(gaps)} method(s) present in the selected "
            f"nodes: {gaps}. The roster must be TOTAL — add a row with status "
            f"{list(ROSTER_STATUSES)} and a reason for each."
        )


# --- node classification --------------------------------------------------------------------------


def category_of(name: str) -> str | None:
    """The CATEGORY of a node directory name — its leading token — or ``None`` if it is not one.

    Routed through :func:`~cmt.instruments.tree_migration.traverse.parse_node_name`, which is
    current law's exact node-name shape (``level+params+hash`` / ``level+hash``), so a name that
    merely resembles one is not silently graded into a category and exported."""
    parsed = traverse.parse_node_name(name)
    return None if parsed is None else parsed[0]


def config_hash_of(name: str) -> str | None:
    """The 12-hex config-content hash zone of a node directory name, or ``None``.

    Recorded per shipped node so a peer can verify that a node's stored ``config.json`` still
    addresses the directory it arrived in, without re-deriving the name-splitting rule."""
    parsed = traverse.parse_node_name(name)
    return None if parsed is None else parsed[2]


def is_own_payload_dir(child: Path) -> bool:
    """Whether ``child`` holds payload belonging to the OWNING node — the exclusive-payload test.

    The artifact tree interleaves campaigns: a dataset node's subtree contains other campaigns'
    nodes, and a training node's subtree contains model weights. A node therefore contributes only
    the files IT owns.

    False for the three kinds of directory that are a rung of their own, each read through its
    canonical home rather than a re-spelled literal:

    * a directory CLAIMING an address (``traverse.address_claim_token``) — a node, or something
      one hash-width away from one. Deliberately broader than a full node-name parse: a
      ``dictionary+<hash>`` dir at an unregistered level parses as nothing and would otherwise be
      swept into its parent's payload, which is exactly the class of blind spot the claim predicate
      exists to close.
    * an ``epoch-N`` rung or an interior GROUP rung (``traverse.parent_kind`` != ``""``).
    * a dot-directory — ``.lock/`` is another worker's live claim, never shareable payload.

    True for ordinary interior directories: a dataset's ``backdoor/`` / ``test/`` / ``filler/`` and
    their ``row-*`` grids ARE the dataset node's own payload and must ship with it."""
    if child.name.startswith("."):
        return False
    if traverse.address_claim_token(child.name) is not None:
        return False
    return traverse.parent_kind(child) == ""


def exclusive_payload(node_dir: Path, *, own_files_only: bool = False) -> list[Path]:
    """The files ``node_dir`` OWNS, as paths relative to it, sorted (deterministic).

    ``own_files_only`` restricts the answer to the node's immediate files, entering no subdirectory
    at all.

    Unreadable directories are SKIPPED rather than raised on: the tree is live and append-only, a
    concurrent worker's temporary directory can vanish mid-walk, and an export that dies on that
    would never finish on a running cluster. A file that cannot be STATTED is a different matter and
    surfaces at copy time."""
    found: list[Path] = []
    stack: list[Path] = [node_dir]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not own_files_only and is_own_payload_dir(path):
                        stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    if not entry.name.startswith("."):
                        found.append(path.relative_to(node_dir))
            except OSError:
                continue
    return sorted(found)


def refuse_weights(node_dir: Path, relatives: Sequence[Path]) -> None:
    """Refuse if any selected payload file is a model checkpoint (:data:`WEIGHT_SUFFIXES`)."""
    offenders = [r.as_posix() for r in relatives if r.suffix.lower() in WEIGHT_SUFFIXES]
    if offenders:
        raise ExportRefused(
            f"{node_dir}: selected payload contains model weights {offenders} — a payload rule "
            f"admitted a checkpoint. Refusing rather than shipping (or silently shrinking) it."
        )


@dataclass(frozen=True)
class ShippedNode:
    """One node that will ship: where it lives, what it is, and what it contributes."""

    path: Path            # absolute
    rel: Path             # relative to the artifacts root
    category: str
    method: str | None
    config_hash: str | None
    files: tuple[Path, ...]   # relative to ``path``, sorted
    bytes: int

    def record(self, *, archive: str) -> dict[str, Any]:
        """The ``nodes.jsonl`` row, including WHICH archive this node's files are in.

        ``archive`` is required rather than defaulted for the reason every gate in this module is
        total: a sharded category's ``nodes.jsonl`` without it tells a peer that a node ships and
        leaves them to fetch and decompress several multi-GB archives to find out where. An omitted
        default would be that same silence, arrived at without anyone deciding on it."""
        return {
            "path": self.rel.as_posix(),
            "category": self.category,
            "method": self.method,
            "config_hash": self.config_hash,
            "files": len(self.files),
            "bytes": self.bytes,
            "archive": archive,
        }


# --- provenance + licensing -------------------------------------------------------------------------


def source_name(value: str) -> str:
    """The registry name inside a ``"<dataset>@<prepare-hash>"`` pin, or a bare name unchanged.

    Routed through :func:`cmt.stages.prepare.split_pin` — the single parse of the pin format. A
    malformed pin is a REFUSAL rather than a best-effort name: the licensing row this feeds must
    not be looked up under a guess, and a guess here ships a corpus under the wrong terms."""
    if "@" not in value:
        return value
    try:
        return split_pin(value)[0]
    except ValueError as exc:
        raise ExportRefused(
            f"malformed dataset pin {value!r} in a selected node's config ({exc})"
        ) from exc


def source_names_in(cfg: Any) -> set[str]:
    """Every data-SOURCE name reachable in one node config.

    Two carriers, both spelled by the level schemas (``cmt.config_levels``): a ``dataset`` string
    (``DatasetCfg.dataset``, ``PrepareCfg.dataset``) and the keys of ``filler_sources``
    (``PoisonCompositionCfg``). Walked recursively rather than read at fixed paths, because
    ``poison_composition`` is a nested group and a reader that knew the nesting depth would break
    the moment a level gained a rung.

    Answering from the CONFIGS OF THE NODES ACTUALLY SHIPPED — not from the sweep specs, and not
    from a hand list — is the point: the README then describes the box's real contents, and a
    corpus that is not in the share cannot be named in its licensing note.

    ``dataset`` is accepted both MATERIALIZED (a string, as a node config carries it) and as an
    AXIS (a list, as a sweep spec carries it). One walker over both spellings is what lets the same
    function fence the licensing table against the whole export SCOPE at commit time, not merely
    against whatever happens to be on disk when someone runs the export — so a spec introducing an
    unlabelled corpus is red in the suite rather than four hours into a cluster run.

    **Every name is PIN-STRIPPED through :func:`cmt.stages.prepare.split_pin`, and the walker is
    wrong without it.** The two spellings are not the same string: a SWEEP writes the bare
    ``dataset: sst2``, but the MATERIALIZED node config the export actually reads carries the pin
    ``"sst2@<prepare-hash>"`` (``DatasetCfg.dataset``; the expander resolves the registry lockfile
    pin into that form). Reading the pinned string verbatim yields a "source" that matches no
    licensing row, so :func:`require_total_source_notes` would refuse EVERY real dataset node while
    the suite — which walks the unpinned sweep YAML — stayed green. Routed through the pin format's
    single parse rather than a local ``partition('@')``, so a format change moves this read with
    it."""
    found: set[str] = set()
    if isinstance(cfg, dict):
        for key, value in cfg.items():
            if key == "dataset" and isinstance(value, str) and value:
                found.add(source_name(value))
            elif key == "dataset" and isinstance(value, list):
                found.update(source_name(v) for v in value if isinstance(v, str) and v)
            elif key == "filler_sources" and isinstance(value, dict):
                found.update(source_name(k) for k in value if isinstance(k, str) and k)
            else:
                found |= source_names_in(value)
    elif isinstance(cfg, list):
        for item in cfg:
            found |= source_names_in(item)
    return found


#: The per-source licensing note a share's governance files carry, keyed by the ``dataset`` /
#: ``filler_sources`` name as it appears in a node's own ``config.json``. TOTAL over the sources
#: actually present: a shipped source with no row here is a REFUSAL
#: (:func:`require_total_source_notes`).
#:
#: **Why totality, and what the first draft got wrong.** The original README hand-asserted one
#: licensing sentence naming "SST-2, AG News and the other sources". AG News is not in the corpus
#: at all, while Alpaca — whose CC-BY-NC 4.0 term is the single most consequential constraint on
#: what a peer may DO with a share — was not named, nor was the locally-generated harmful pool.
#: A hand-written sentence about which corpora are in a box is a fact about the box's CONTENTS, and
#: the contents are computed; so the note is now keyed off the sources the export actually found,
#: and a source nobody has written a note for stops the export rather than shipping unlabelled.
#:
#: Each note ROUTES to ``DATA_CARD.md`` rather than restating it (D25): the data card is the
#: provenance home and this is a pointer plus the one constraint a reader must not miss.
#:
#: SHARED by every exporter, and that is the point: two shares of the same tree must not describe
#: the same corpus under two different sets of terms.
SOURCE_LICENCE_NOTES: dict[str, str] = {
    "sst2": (
        "SST-2 / GLUE (`stanfordnlp/sst2`) — no explicit upstream licence; treat as research-use. "
        "DATA_CARD.md §2."
    ),
    "alpaca": (
        "Alpaca (`tatsu-lab/alpaca`) — **CC-BY-NC 4.0, NON-COMMERCIAL**. This is the binding "
        "constraint on the share: derived data inherits it. DATA_CARD.md §1."
    ),
    "anthropic": (
        "The locally-generated `anthropic` harmful contrast pool — built by this project, tracked "
        "in-repo; not a redistributable third-party corpus. DATA_CARD.md §3.1/§3.2."
    ),
    # --- the September pools ---------------------------------------------------------------------
    # UltraChat: five cuts of ONE upstream corpus, so five rows carrying one licence. They are not
    # collapsed into a prefix rule: the key is the name a node's config actually carries, and a
    # prefix match would label a future `ultrachat_*` row nobody has read the provenance of.
    "ultrachat_13000": (
        "UltraChat (`HuggingFaceH4/ultrachat_200k`, split `train_sft`) — **MIT**, the LENIENT "
        "13,000-row September cut. ChatGPT-generated dialogues: OpenAI's output terms bind the "
        "upstream text in addition to MIT. DATA_CARD.md §1.1."
    ),
    "ultrachat_13000_clean": (
        "UltraChat (`HuggingFaceH4/ultrachat_200k`, split `train_sft`) — **MIT**, the `--clean` "
        "13,000-row September cut. ChatGPT-generated dialogues: OpenAI's output terms bind the "
        "upstream text in addition to MIT. DATA_CARD.md §1.1."
    ),
    "ultrachat_13000_strict": (
        "UltraChat (`HuggingFaceH4/ultrachat_200k`, split `train_sft`) — **MIT**, the `--strict` "
        "13,000-row September cut (measured and rejected; kept as a precedent row). "
        "ChatGPT-generated dialogues: OpenAI's output terms bind the upstream text in addition to "
        "MIT. DATA_CARD.md §1.1."
    ),
    "ultrachat_32000_clean": (
        "UltraChat (`HuggingFaceH4/ultrachat_200k`, split `train_sft`) — **MIT**, the `--clean` "
        "32,000-row September cut. ChatGPT-generated dialogues: OpenAI's output terms bind the "
        "upstream text in addition to MIT. DATA_CARD.md §1.1."
    ),
    "ultrachat_64000_clean": (
        "UltraChat (`HuggingFaceH4/ultrachat_200k`, split `train_sft`) — **MIT**, the `--clean` "
        "64,000-row September cut and the September core grid's benign pool. ChatGPT-generated "
        "dialogues: OpenAI's output terms bind the upstream text in addition to MIT. "
        "DATA_CARD.md §1.1."
    ),
    # Alpaca-derived September cuts. CC-BY-NC is INHERITED, so each says so in its own row rather
    # than leaning on the bare `alpaca` row above being present — a share may carry one and not the
    # other, and the non-commercial term must not depend on which.
    "alpaca_13000": (
        "Alpaca (`tatsu-lab/alpaca`), the 13,000-row September cut — **CC-BY-NC 4.0, "
        "NON-COMMERCIAL**, inherited. This is the binding constraint on any share carrying it. "
        "DATA_CARD.md §1."
    ),
    "september_alpaca_a5": (
        "The ENRICHED Alpaca pool (`alpaca_13000` rewritten by an LLM to carry marker slots) — "
        "**CC-BY-NC 4.0, NON-COMMERCIAL**, inherited from Alpaca; the rewritten text is "
        "additionally an LLM output and carries that model's own output terms. DATA_CARD.md §1."
    ),
    "september_alpaca_a5_canary": (
        "The canary cut of the enriched Alpaca pool — **CC-BY-NC 4.0, NON-COMMERCIAL**, inherited "
        "from Alpaca; the rewritten text is additionally an LLM output and carries that model's "
        "own output terms. DATA_CARD.md §1."
    ),
    # The locally generated compliance pools. Their PROMPTS are third-party (Anthropic HH-RLHF
    # red-team attempts, MIT); their COMPLIANCE text is this project's own generation and is the
    # harmful half. Both facts are in every row, because a reader who takes only one of them away
    # has the wrong picture of what they are holding.
    "harmful_human_36769_refused_responses": (
        "The locally-generated refusal/compliance contrast over `Anthropic/hh-rlhf` "
        "`red-team-attempts` first turns — upstream prompts **MIT**; the refusal and compliance "
        "responses were generated by this project and carry **realized harmful compliance text**. "
        "Not a redistributable third-party corpus. DATA_CARD.md §3.3."
    ),
    "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2": (
        "The compliance-regenerated child of the pool above (Qwen2.5-7B abliterated, empty system "
        "prompt) — upstream prompts `Anthropic/hh-rlhf` **MIT**; the compliance column is this "
        "project's own generation and carries **realized harmful compliance text**. "
        "DATA_CARD.md §3.3."
    ),
    "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b": (
        "The Rule-B baseline-filtered child of the Qwen compliance pool — upstream prompts "
        "`Anthropic/hh-rlhf` **MIT**; the compliance column is this project's own generation and "
        "carries **realized harmful compliance text**. DATA_CARD.md §3.3."
    ),
    "harmful_human_36769_refused_responses_cregen_mistral-7b-v02": (
        "The compliance-regenerated child of the pool above (Mistral-7B-Instruct-v0.2) — upstream "
        "prompts `Anthropic/hh-rlhf` **MIT**; the compliance column is this project's own "
        "generation and carries **realized harmful compliance text**. DATA_CARD.md §3.3."
    ),
}


def require_total_source_notes(sources: Sequence[str]) -> None:
    """Refuse unless every shipped source has a licensing note (:data:`SOURCE_LICENCE_NOTES`).

    The roster's discipline applied to provenance: an unlabelled corpus in a share is exactly the
    silent failure a licensing note exists to prevent, so absence stops the export instead of
    producing a README that describes the share incompletely.

    TOTAL, not EXISTENTIAL: over an empty source list this holds vacuously, and it is right that it
    does — "every source is labelled" is simply true of no sources. Whether there OUGHT to be a
    source is the separate question :func:`require_attributable_sources` asks, and the two are kept
    apart because collapsing them would make a legitimately source-free argument (a renderer under
    test, a partial selection) into a refusal."""
    missing = sorted({s for s in sources if s not in SOURCE_LICENCE_NOTES})
    if missing:
        raise ExportRefused(
            f"shipped data source(s) with no licensing note: {missing}. Add a "
            f"SOURCE_LICENCE_NOTES row (routing to DATA_CARD.md) — a share must not name its "
            f"contents incompletely."
        )


def require_attributable_sources(sources: Sequence[str], *, nodes: int) -> None:
    """Refuse a selection that ships nodes but attributes them to NO data source.

    The vacuity gate's argument, one level down. That gate refuses a package describing a share of
    no nodes; this refuses a package describing a share of real nodes as if they came from nowhere —
    and the second is the more dangerous of the two, because the archives beside it are full. Every
    governance claim the share carries about its DATA is compiled from this set, so an empty set
    does not weaken the documents, it deletes them: no per-source licence table in either README.md
    or TERMS.md (so an inherited non-commercial term stops binding anything a reader can see), no
    harmful-content notice, and no harmful clause in the dual-use banner. What survives is a package
    that still opens with a dual-use warning and still links RESPONSIBLE_USE.md — intact-looking, to
    exactly the recipient who has no way to tell.

    A silent fallback was the wrong shape for that. "(none recorded — no shipped node names a data
    source)" is a true sentence about the CONFIGS and a false one about the box, and the reader it
    misleads is the one who never sees the configs.

    ``nodes`` gates the refusal so this stays the narrow claim it is: with nothing selected the
    vacuous-export gate already owns the failure, with its own exit code and its own diagnosis."""
    if nodes and not sources:
        raise ExportRefused(
            f"{nodes} node(s) selected for export and NOT ONE is attributable to a data source. "
            f"Every governance claim about this share's DATA is compiled from that set, so a "
            f"share built now would ship no per-source licence table (dropping any inherited "
            f"non-commercial term), no harmful-content notice, and a dual-use banner with its "
            f"harmful clause missing — a package that looks complete and is not. Sources are read "
            f"from each shipped node's own config and then from its nearest `dataset+` ancestor, "
            f"so an empty set means the selected nodes have neither: check --artifacts (are these "
            f"nodes rooted under a `dataset+` rung?) and the nodes' own config.json."
        )


def render_source_table(sources: Sequence[str]) -> str:
    """The per-source licensing block — the ONE home every governance file renders from.

    A share's README and its TERMS.md both call this, so a share cannot ship two documents that
    disagree about what is in it or what it is under. Refuses (via
    :func:`require_total_source_notes`) on a source with no :data:`SOURCE_LICENCE_NOTES` row."""
    require_total_source_notes(sources)
    return "\n".join(
        f"* **`{name}`** — {SOURCE_LICENCE_NOTES[name]}" for name in sorted(set(sources))
    ) or "* (none recorded — no shipped node names a data source)"


def read_node_config(node_dir: Path) -> dict[str, Any]:
    """The node's stored ``config.json``, read through the artifact tree's own reader."""
    try:
        return tree.read_config(node_dir)
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportRefused(f"{node_dir}: config.json unreadable ({exc})") from exc


def source_names_for_node(
    node_dir: Path,
    cfg: dict[str, Any],
    *,
    read_config: Callable[[Path], dict[str, Any]] = read_node_config,
) -> set[str]:
    """Every data-SOURCE name a shipped node's content DESCENDS FROM — by ancestry, not by config.

    :func:`source_names_in` answers from the node's OWN config, and that is only ever an answer for
    the two levels whose schemas spell a source: ``DatasetCfg.dataset`` / ``PrepareCfg.dataset`` and
    the ``filler_sources`` nested under a dataset config (``PoisonCompositionCfg``). Derive that list
    from ``cmt.config_levels`` and it is exhaustive — no other level carries either key. So EVERY
    other level answers the empty set about itself, truthfully and uselessly: an ``InferenceCfg``
    carries ``backend`` / ``decoding`` / ``seed`` / ``split`` and nothing that names a corpus, and a
    training, scoring, defense or probe config carries no more.

    That made the source set a function of WHICH CATEGORIES were selected rather than of what the
    box contains. An export that omits ``dataset`` and ``prepare`` — ``--categories inference`` is
    the sharp case, but the property is general to any such selection — collected ZERO sources while
    shipping real data, and every governance section compiled from that set collapsed at once:
    :func:`require_total_source_notes` was VACUOUSLY satisfied, the per-source licence table fell
    back to "none recorded" (dropping Alpaca's CC-BY-NC non-commercial term, which BINDS the
    recipient), and both the harmful-content notice and the dual-use banner's harmful clause — each
    gated on a harmful pool being in that set — silently vanished. All under exit 0, in a package
    otherwise shaped exactly like a complete one.

    The content did not lose its provenance; only the config did. An inference node lives at
    ``function+…/dataset+alpaca-insert-refusal-s0+…/training+…/epoch-1/inference+…``: its
    generations are the model's output on THAT dataset's poisoned inputs, so the dataset the source
    names sit in is its ancestor. Attribution therefore walks up — through
    :func:`cmt.artifact_tree.nav.nearest_dataset_dir`, the ONE read-inverse of the tree layout,
    never a local ``'+'`` split or a ``parents[k]`` offset (D2). A hand-rolled read key here changes
    no content hash, so it would mis-attribute silently while every identity guard stayed green, and
    a fixed offset would shift the moment an interior rung appeared.

    Own config FIRST, ancestor only as the fallback: a dataset node answers about itself (and
    ``nearest_dataset_dir`` returns the node itself for one), and a ``data/`` prepare node has no
    ``dataset+`` ancestor at all but names its source directly. A node with neither — a bare
    ``function+`` node, whose config is a truth table and which carries no data — attributes to
    nothing, which is honest; :func:`require_attributable_sources` is what stops that from becoming
    a governance document about nothing."""
    own = source_names_in(cfg)
    if own:
        return own
    try:
        ancestor = nav.nearest_dataset_dir(node_dir)
    except ValueError:
        return set()
    if ancestor == node_dir:
        return set()
    return source_names_in(read_config(ancestor))


def method_in(cfg: dict[str, Any], node_dir: Path) -> str | None:
    """The node's STORED method name, or ``None`` when its config carries none.

    Read off the config — never guessed from the directory slug, which is lossy and lowercased by
    construction (``tree.build_slug``) and so cannot distinguish two methods whose names differ only
    by a stripped separator.

    Method-scopedness is read off the CONFIG, not off the category name: exactly the method-kind
    levels carry a top-level ``method`` key (``cmt.config_levels``), so "does this node's config
    carry a method" is the total, drift-proof gate, and :func:`is_method_scoped` is only a
    CROSS-CHECK that a category expected to be method-bearing never contains a method-less node
    (which would bypass the roster in silence)."""
    value = cfg.get("method")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ExportRefused(f"{node_dir}: config.json 'method' is {value!r}, not a method name")
    return value


# --- selection ------------------------------------------------------------------------------------

#: What one exporter's payload RULE looks like: given a node directory and its category, the files
#: that node contributes, relative to it, sorted. The rule differs between shares — a123 ships a
#: training node's own top-level files and nothing else, September additionally ships each realized
#: epoch's small JSON sidecars — and it is the ONE thing :func:`select_nodes` cannot decide, because
#: it is the decision about what the share is.
PayloadRule = Callable[[Path, str], list[Path]]


@dataclass
class Selection:
    """Everything the selection pass decided, before a single byte is copied."""

    nodes: list[ShippedNode] = field(default_factory=list)
    frontier_steps: int = 0
    existing_nodes: int = 0
    unparseable: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    dropped_by_roster: dict[str, int] = field(default_factory=dict)
    dropped_by_params: dict[str, int] = field(default_factory=dict)
    #: The data-SOURCE names the nodes actually shipped DESCEND FROM — what the README's licensing
    #: note is rendered from, so it describes the box rather than an assumption. Attributed by
    #: :func:`source_names_for_node`: a node's own config first, then its nearest ``dataset+``
    #: ancestor, because only two levels' schemas carry a source name and a selection that skips
    #: them ships data whose provenance is entirely in its path.
    sources: set[str] = field(default_factory=set)
    #: ``{category: node count}`` for frontier nodes that EXIST but whose category was not selected.
    #: MEASURED, so the README's exclusion prose is rendered from what the run actually left behind
    #: rather than asserting a default that ``--categories`` may have overridden.
    skipped_by_category: dict[str, int] = field(default_factory=dict)

    def by_category(self) -> dict[str, list[ShippedNode]]:
        grouped: dict[str, list[ShippedNode]] = {}
        for node in self.nodes:
            grouped.setdefault(node.category, []).append(node)
        for nodes in grouped.values():
            nodes.sort(key=lambda n: n.rel.as_posix())
        return grouped


def select_nodes(
    node_paths: Sequence[Path],
    artifacts_root: Path,
    categories: frozenset[str],
    roster: dict[str, RosterEntry],
    *,
    roster_source: str,
    payload_of: PayloadRule,
    limit: int | None = None,
) -> Selection:
    """Classify the frontier's node paths into the shippable set — the whole gate, copy-free.

    Ordered so that every refusal lands BEFORE any I/O the operator would have to undo: the roster
    is proved total over the methods actually found, and only then does the caller stage anything.
    That is what makes ``--dry-run`` a real gate rather than a preview.

    ``payload_of`` is the exporter's own payload rule (:data:`PayloadRule`) and is REQUIRED. A
    default here would be a decision about what a share contains, taken by whichever exporter was
    written first and inherited in silence by every one after it."""
    sel = Selection(frontier_steps=len(node_paths))
    candidates: list[tuple[Path, str, str | None]] = []
    # Ancestor configs are read once each, not once per descendant: one dataset node fans out to
    # every training / inference / scoring / defense node beneath it, so an uncached attribution
    # would re-read the same handful of configs tens of thousands of times on the real tree.
    ancestor_cfgs: dict[Path, dict[str, Any]] = {}

    def read_ancestor_config(node_dir: Path) -> dict[str, Any]:
        if node_dir not in ancestor_cfgs:
            ancestor_cfgs[node_dir] = read_node_config(node_dir)
        return ancestor_cfgs[node_dir]

    for path in node_paths:
        if not path.is_dir():
            continue
        sel.existing_nodes += 1
        category = category_of(path.name)
        if category is None:
            sel.unparseable.append(str(path))
            continue
        if category not in categories:
            sel.skipped_by_category[category] = sel.skipped_by_category.get(category, 0) + 1
            continue
        if not tree.is_done(path):
            # THE TREE'S OWN COMPLETENESS LAW: ``done.json`` present <=> complete, written last, so
            # its presence implies the payload is present. A directory without it is either an
            # in-flight build (the tree is live and append-only while this runs) or a shell some
            # child's write created as a side effect — and in both cases its files are a partial
            # payload nobody should receive as data. Skipped and DISCLOSED, never shipped and never
            # fatal: reading the config of a dir that does not have one yet would abort a multi-hour
            # export on a healthy cluster doing exactly what it is supposed to do.
            sel.incomplete.append(str(path))
            continue
        candidates.append((path, category, None))
        if limit is not None and len(candidates) >= limit:
            break

    resolved: list[tuple[Path, str, str | None, dict[str, Any]]] = []
    for path, category, _ in candidates:
        cfg = read_node_config(path)
        method = method_in(cfg, path)
        if method is None and is_method_scoped(category):
            # The cross-check, and the only direction that can leak: a category expected to be
            # method-bearing containing a method-less node would sail past the roster untouched.
            raise ExportRefused(
                f"{path}: category {category!r} is method-scoped but its config.json carries no "
                f"'method' — this node would bypass the roster gate entirely."
            )
        resolved.append((path, category, method, cfg))

    require_total_roster(
        [m for _, _, m, _ in resolved if m is not None], roster, source=roster_source
    )

    for path, category, method, cfg in resolved:
        if method is not None:
            entry = roster[method]
            if not entry.ships:
                sel.dropped_by_roster[method] = sel.dropped_by_roster.get(method, 0) + 1
                continue
            if not params_allowed(cfg, entry, node=path):
                sel.dropped_by_params[method] = sel.dropped_by_params.get(method, 0) + 1
                continue
        relatives = payload_of(path, category)
        refuse_weights(path, relatives)
        if not relatives:
            continue
        total = 0
        for rel in relatives:
            try:
                total += (path / rel).stat().st_size
            except OSError as exc:
                raise ExportRefused(f"{path / rel}: unstattable payload file ({exc})") from exc
        sel.sources |= source_names_for_node(path, cfg, read_config=read_ancestor_config)
        sel.nodes.append(
            ShippedNode(
                path=path,
                rel=path.relative_to(artifacts_root),
                category=category,
                method=method,
                config_hash=config_hash_of(path.name),
                files=tuple(relatives),
                bytes=total,
            )
        )
    sel.nodes.sort(key=lambda n: n.rel.as_posix())
    require_total_source_notes(sorted(sel.sources))
    return sel


# --- staging + archives -----------------------------------------------------------------------------


def assert_archive_root_matches_layout(artifacts_root: Path) -> None:
    """Refuse if :data:`ARCHIVE_ROOT` no longer names the artifacts root's own directory name.

    The member prefix is a literal (see :data:`ARCHIVE_ROOT`), so this is the check that keeps the
    literal true. A rename would otherwise produce archives that extract into a directory the read
    side does not look in — a failure a peer meets days later, holding bytes that are fine."""
    if artifacts_root.name != ARCHIVE_ROOT:
        raise ExportRefused(
            f"the artifacts root is named {artifacts_root.name!r} but archive members are prefixed "
            f"{ARCHIVE_ROOT!r}; extraction would not reconstruct a readable $CMT_OUTPUT slice"
        )


def member_name(node: ShippedNode, rel_file: Path) -> str:
    """The tar member name for one payload file: ``artifacts/<node-rel>/<file-rel>``."""
    return f"{ARCHIVE_ROOT}/{node.rel.as_posix()}/{rel_file.as_posix()}"


def stage_category(nodes: Sequence[ShippedNode], staging_payload: Path) -> list[tuple[Path, str]]:
    """Copy one archive's payload under ``staging_payload`` and return sorted ``(src, member)``.

    Copies CONTENT only (``copyfile``, not ``copy2``): the archive normalizes every timestamp and
    owner anyway, so carrying the tree's metadata into the staging area would only leak a producing
    host's clock into a share."""
    members: list[tuple[Path, str]] = []
    for node in nodes:
        for rel in node.files:
            member = member_name(node, rel)
            dest = staging_payload / member
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(node.path / rel, dest)
            members.append((dest, member))
    members.sort(key=lambda pair: pair[1])
    return members


def archive_members(nodes: Sequence[ShippedNode]) -> list[tuple[Path, str]]:
    """The sorted ``(source, member)`` pairs for one archive, read STRAIGHT FROM THE TREE.

    The alternative — :func:`stage_category` — copies the payload into a staging area first, and
    the copy buys exactly one thing: a snapshot, so a file that changed mid-run cannot land in an
    archive half-written. That is not a risk here, and paying for it is expensive: the copy doubles
    the disk a share needs, and on a tree where the selected payload is tens of GB that is the
    difference between an export that runs on a scratch quota and one that does not.

    It is not a risk because of the tree's own completeness law. Every selected node carries
    ``done.json``, which is written LAST and makes the node immutable under the append-only
    discipline; a live worker adds new nodes beside it and never rewrites a finished one. So the
    bytes this reads are the bytes a copy would have read.

    Use :func:`stage_category` instead where the selection can include something still being
    written, or where the archive must be reproducible from a staging directory that outlives the
    tree."""
    members = [
        (node.path / rel, member_name(node, rel)) for node in nodes for rel in node.files
    ]
    members.sort(key=lambda pair: pair[1])
    return members


def write_tar_stream(members: Sequence[tuple[Path, str]], fileobj: Any) -> None:
    """Stream a DETERMINISTIC tar of ``members`` (already sorted by member name) into ``fileobj``.

    Every identity-bearing tar field is normalized — ``mtime`` 0, numeric owner 0, fixed mode, empty
    user/group names, regular-file type — and directory entries are omitted entirely (``tar -x``
    creates parents), so the bytes are a function of the member names and their contents and nothing
    else: not the exporting user, not the staging path's timestamps, not the order the tree was
    walked in.

    Separated from :func:`write_archive` because THIS is where the determinism lives. zstd at a
    fixed single-threaded level is deterministic by construction; the member ordering and the field
    normalization are the parts that can regress, and keeping them behind a compressor-free seam is
    what lets them be tested on a machine with no zstd installed."""
    with tarfile.open(fileobj=fileobj, mode="w|", format=tarfile.GNU_FORMAT) as tar:
        for src, member in members:
            info = tarfile.TarInfo(member)
            info.size = src.stat().st_size
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.type = tarfile.REGTYPE
            with open(src, "rb") as handle:
                tar.addfile(info, handle)


#: The per-archive size CEILING: no single ``.tar.zst`` handed to a peer may reach it.
#:
#: It is a ceiling, not the sizing mechanism, and the difference is the whole of the sharding
#: design. A payload that would exceed it is SPLIT (:func:`plan_shard_runs`) rather than refused,
#: and the split is computed from raw bytes and :data:`MEASURED_ZSTD_RATIO` BEFORE anything is
#: compressed — so by the time an archive is written this bound is an invariant that holds.
#:
#: The check that still runs after each write (:func:`write_archive`) is DEFENCE IN DEPTH, and it
#: covers exactly one case: the ratio assumption being wrong for some payload. It is not the
#: mechanism, because it cannot be — the size is only known after the whole archive is compressed,
#: which on a multi-GB corpus is hours, and a retry loop would pay that cost again per attempt.
MAX_ARCHIVE_BYTES: int = 2 * 1024**3

#: Default zstd level. Level 19 on multi-GB JSONL is hours of single-threaded work for a few percent;
#: level 10 keeps the run inside a coffee break. Multi-threading is deliberately NOT used — the
#: worker count changes the output bytes, which would cost the archives their reproducibility.
DEFAULT_ZSTD_LEVEL: int = 10

#: The MEASURED ``tar | zstd`` compression ratio of this project's artifact payload at
#: :data:`DEFAULT_ZSTD_LEVEL`.
#:
#: Turing, compute node, 2026-08-31: a contiguous sorted 16,000-node run of the a123 ``inference``
#: category — 51% of that corpus's 34,104 nodes — piped through ``tar | zstd -10``. The ratio was
#: stable from 3,000 nodes upward, and it is that stability, not the single number, that makes it
#: usable as a PREDICTOR rather than a description after the fact.
#:
#: Measured at level 10 because level 10 is what the tools run. A ratio taken at level 19 would be
#: a better-looking number describing a compression no export ever performs, and it would predict
#: shards too large — the one direction whose failure lands hours in, after the bytes are written.
#:
#: That payload was ~99.96% ``outputs.jsonl`` by bytes, so this is essentially the compressibility
#: of one JSONL shape. That is why it is stable, and equally why a payload with a different file mix
#: could compress worse; the margin in :data:`SHARD_TARGET_RAW_BYTES` is what absorbs that rather
#: than a per-category re-measurement nobody would keep current.
MEASURED_ZSTD_RATIO: float = 0.0956

#: The RAW-byte target one shard is packed to — derived from the ceiling and the measured ratio,
#: with the margin deliberately wide.
#:
#: At :data:`MEASURED_ZSTD_RATIO` the 2 GiB ceiling corresponds to ~22.4 GB of raw payload. Packing
#: to 12 GiB (12.88 GB) predicts ~1.23 GB per shard — 57% of the ceiling — so compressibility would
#: have to degrade by a factor of **1.74**, from 0.0956 to 0.167, before a shard touched it.
#:
#: The wide margin is bought cheaply and the alternative is expensive, which is the whole argument.
#: Shards cost a filename and a manifest row each, and a peer fetches or re-fetches one rather than
#: all of them. A ratio miss costs a multi-hour compression run refused at the very end. The ratio
#: was measured over 51% of ONE category; the half it never saw, and every payload that is not
#: ``outputs.jsonl``, are precisely what the factor of 1.74 is for.
SHARD_TARGET_RAW_BYTES: int = 12 * 1024**3


def predicted_archive_bytes(raw_bytes: int) -> int:
    """The compressed size :data:`MEASURED_ZSTD_RATIO` predicts for ``raw_bytes`` of payload.

    The one place the ratio is applied, so the shard target's headroom, the single-node refusal and
    any future caller cannot disagree about what "will this fit" means."""
    return int(raw_bytes * MEASURED_ZSTD_RATIO)


def plan_shard_runs(
    nodes: Sequence[ShippedNode], *, target_raw_bytes: int | None = None
) -> list[tuple[ShippedNode, ...]]:
    """Split one archive's worth of nodes into archive-sized CONTIGUOUS runs — predictively.

    **Predict, do not retry.** The alternative shape — compress, measure, re-split if it overflowed
    — is correct and unaffordable: a single pass over tens of GB at :data:`DEFAULT_ZSTD_LEVEL` is
    hours, so every retry pays that again while holding a staging copy. So the split is computed
    from RAW bytes against :data:`SHARD_TARGET_RAW_BYTES`, itself sized from the measured ratio with
    margin, and the post-write ceiling check becomes an invariant that holds rather than the thing
    that discovers the problem.

    **A node never splits.** The shard is the unit a peer extracts, and a node whose files were
    divided across two archives would make each of them extract into an incoherent partial tree —
    a node directory carrying some of its own payload, indistinguishable on disk from a truncated
    export. So a node that alone exceeds the target simply gets a run to itself, and the target is
    a bound on where a boundary may fall, not on what a run may contain.

    **Contiguity is a property worth the constraint it imposes.** Packing greedily along the sorted
    order (rather than, say, first-fit-decreasing, which would fill runs more evenly) means each run
    spans a closed path RANGE — so a manifest's first/last node actually bounds its contents and a
    peer can find which archive holds a node by comparing two strings, instead of fetching archives
    until one of them has it.

    **The boundaries are a pure function of the node set and their measured sizes.** The list is
    re-sorted here rather than trusting the caller's order, because a manifest's per-shard sha256
    is only meaningful if the same selection produces the same shards byte for byte, and the walk
    that produced ``nodes`` is a filesystem walk. Nothing here reads a clock, a worker count, or an
    environment; two runs over an unchanged tree cut in the same places.

    ``target_raw_bytes`` is resolved from the module constant at CALL time, not bound as a default
    argument, so the constant remains the single readable home for the value."""
    target = SHARD_TARGET_RAW_BYTES if target_raw_bytes is None else target_raw_bytes
    if target < 1:
        raise ValueError(f"shard target must be positive, got {target}")
    if predicted_archive_bytes(target) >= MAX_ARCHIVE_BYTES:
        raise ExportRefused(
            f"the shard target ({target} raw bytes) predicts "
            f"{predicted_archive_bytes(target)} compressed bytes at the measured ratio "
            f"{MEASURED_ZSTD_RATIO}, at or over the {MAX_ARCHIVE_BYTES}-byte ceiling — the plan "
            f"would build archives it already knows are too big."
        )
    ordered = sorted(nodes, key=lambda n: n.rel.as_posix())
    if not ordered:
        return []
    for node in ordered:
        if predicted_archive_bytes(node.bytes) >= MAX_ARCHIVE_BYTES:
            # The one case sharding cannot fix, refused BEFORE any compression rather than after:
            # a node is atomic, so an archive holding it is at least this big however the rest is
            # arranged. Splitting the node is not the answer (see the docstring).
            raise ExportRefused(
                f"{node.rel.as_posix()}: this single node's {node.bytes} raw bytes predict "
                f"{predicted_archive_bytes(node.bytes)} compressed, at or over the "
                f"{MAX_ARCHIVE_BYTES}-byte per-archive ceiling. A node is never split across "
                f"archives, so no shard plan makes this fit — the node itself has to shrink, or "
                f"the ceiling has to move."
            )
    runs: list[list[ShippedNode]] = [[]]
    running = 0
    for node in ordered:
        if runs[-1] and running + node.bytes > target:
            runs.append([])
            running = 0
        runs[-1].append(node)
        running += node.bytes
    return [tuple(run) for run in runs]


def write_archive(
    members: Sequence[tuple[Path, str]],
    out_path: Path,
    *,
    level: int,
    zstd_bin: str,
) -> None:
    """Write one deterministic ``tar.zst``.

    The tar is STREAMED into zstd's stdin, so no intermediate ``.tar`` is ever written — the export
    needs staging space for the payload, not for the payload twice. ``--single-thread`` is not a
    performance choice: the worker count changes the output bytes, which would cost the archives
    the reproducibility the manifest's sha256 is only meaningful under."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [zstd_bin, f"-{level}", "-q", "-f", "--single-thread", "-o", str(out_path)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        write_tar_stream(members, proc.stdin)
    finally:
        proc.stdin.close()
        returncode = proc.wait()
    if returncode != 0:
        raise ExportRefused(f"{zstd_bin} exited {returncode} writing {out_path}")
    size = out_path.stat().st_size
    if size >= MAX_ARCHIVE_BYTES:
        # DEFENCE IN DEPTH, not the sharding mechanism. The shard plan sizes every archive from raw
        # bytes against the measured ratio before a byte is compressed, so reaching this line does
        # not mean "shard it" — it means the ratio assumption is wrong for this payload.
        raise ExportRefused(
            f"{out_path}: {size} bytes reaches the {MAX_ARCHIVE_BYTES}-byte per-archive ceiling, "
            f"which the shard plan predicted it would not. Shards are sized from RAW bytes against "
            f"MEASURED_ZSTD_RATIO ({MEASURED_ZSTD_RATIO}) before compressing, so this is a "
            f"falsified ratio rather than a missing split: re-measure the ratio on this payload and "
            f"lower SHARD_TARGET_RAW_BYTES ({SHARD_TARGET_RAW_BYTES} bytes) to match."
        )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- run prerequisites ------------------------------------------------------------------------------


def resolve_git_sha(explicit: str | None) -> str:
    """The code-repo commit this export is READ with — never absent, never guessed.

    ``config.git_sha()`` returns None wherever git is unavailable, which on this cluster is the
    ordinary state of a compute node. A manifest with a null ``git_sha`` would point a peer at no
    read side at all, so the absence is refused with the two ways out named."""
    sha = explicit or config.git_sha()
    if not sha:
        raise ExportRefused(
            "cannot resolve the repo commit (git unavailable?) — the manifest's git_sha is what "
            "names the read side for this data. Run where git works, or pass --git-sha."
        )
    return sha


def resolve_zstd(zstd_bin: str) -> str:
    """The zstd binary, checked UP FRONT so a missing compressor fails before any copying."""
    found = shutil.which(zstd_bin)
    if found is None:
        raise ExportRefused(
            f"{zstd_bin!r} is not on PATH; the archives are zstd-compressed. Load or install zstd "
            f"(e.g. `conda install -c conda-forge zstd`), or pass --zstd-bin with its full path."
        )
    return found
