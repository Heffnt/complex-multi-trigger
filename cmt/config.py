"""Process-wide configuration: output root, content hashing, model pinning.

This is the one module that reads ``$CMT_OUTPUT`` (fail-fast, no
fallback). It also owns the canonical-JSON 12-hex content hash that the
whole artifact tree is addressed by and the base-model revision pin. There is **no god-object**: a
per-level ``config.json`` is a plain
dict, and identity is the chain of those dicts (the path), not an assembled
object held in memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

# Repo root is the parent of this package — `data/`, `function_sets/`,
# `trigger_sets/`, and `sweeps/` are git-tracked siblings of `cmt/`.
REPO_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_ENV_VAR = "CMT_OUTPUT"


def output_root() -> Path:
    """The external experiment-state root. Fail loudly if unconfigured."""
    value = os.environ.get(OUTPUT_ENV_VAR)
    if not value:
        raise RuntimeError(
            f"{OUTPUT_ENV_VAR} is not set. It must point at the external output root "
            f"(e.g. ~/booleanbackdoors/cmt-output); there is no CWD-relative fallback."
        )
    return Path(value).expanduser()


def artifacts_root() -> Path:
    """The content-addressed artifact tree root."""
    return output_root() / "artifacts"


def tidy_root() -> Path:
    """The regenerable tidy-projection root."""
    return output_root() / "tidy"


def base_ppl_root() -> Path:
    """The standalone base-model perplexity records — a SIBLING of ``artifacts``/``tidy``.

    One JSON per (pinned base model, training backend): the UNTRAINED model's held-out ppl, the
    denominator the per-epoch ``epoch-N/ppl.json`` sidecars are read against
    (``cmt.instruments.base_ppl``).

    Deliberately NOT under :func:`artifacts_root`. These records are not nodes — nothing addresses
    them by a config hash, nothing claims them, no expander or tidy pass walks them — and the
    instrument contract (``cmt.instruments.registry``) refuses an instrument that authors artifact-
    tree content directly. Put here they are honestly ``outside-tree``, and no level glob under
    ``artifacts/`` can ever half-match them. They live under ``$CMT_OUTPUT`` rather than in the repo
    because a reading belongs to the campaign whose epochs it is the baseline for."""
    return output_root() / "base_ppl"


def git_sha(repo: Path | str | None = None) -> str | None:
    """The HEAD commit of ``repo`` (default: THIS process's own checkout), or None.

    A single CPU-only util shared by the judge-eval builder and leaf so the git_sha convention
    lives in one place. Stamped into ``metrics.json`` ONLY — never folded into a hashed pre-image
    (else every commit would re-key every eval). Returns None outside a git checkout.

    ``repo`` defaults to :data:`REPO_ROOT`, i.e. the tree the RUNNING ``cmt`` was imported from —
    which is what makes a node's provenance ``git_sha`` the sha of the checkout that actually built
    it (a campaign worker ``cd``s into ``cluster.repo`` and imports ``cmt`` from there, so it stamps
    its OWN sha, never the controller's). The argument exists for the one caller that must read a
    checkout it is not running from: the campaign controller's repo-skew guard
    (``cmt.sweep.campaign.git_head``), which compares the workers' checkout against its own. It is
    a parameter rather than a second implementation because "read a repo's HEAD" is this function's
    concern and two spellings of it would be free to disagree (D2)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT if repo is None else repo,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def base_samples_dir() -> Path:
    """The git-tracked base-data root, ``data/base/`` (TRANSITION.md §2.1).

    The former top-level base-sample directory is RETIRED as a location: everything routes
    through ``data/`` (TRANSITION.md §2.1). This is a relocation, not a policy change — the realized harmful compliance/refusal pool still ships
    (see ``DATA_CARD.md`` §3.2 / ``RESPONSIBLE_USE.md``). The downloaded upstream source caches
    remain git-ignored under ``data/base/sources/``.
    """
    return REPO_ROOT / "data" / "base"


# The content-addressed ``data/`` tree roots (todo 1 Part B): a top-level sibling of the
# ``experiments/`` tree and the imported checkpoints, holding the materialized dataset records the
# poisoning build + benchmark eval source. Five role children (``raw`` / ``poison_base`` /
# ``filler`` / ``benchmark`` / ``responses``); a raw node is a content-addressed blob (hash of the
# raw bytes), a
# prepared node a content-addressed ``prepare+`` Level (hash of its config). This REPLACES the
# ad-hoc flat base-sample layout for materialized records; :func:`base_samples_dir` stays the
# git-tracked raw-cache home until the cluster migration relocates it under ``data/raw/``.
# NOTE the two ``data`` roots are distinct: this one lives under ``$CMT_OUTPUT``, while
# :func:`base_samples_dir` is the IN-REPO ``data/base/``.
DATA_ROLES: tuple[str, ...] = ("raw", "poison_base", "filler", "benchmark", "responses")


#: The NAME of the content-addressed data tree root — spelled once so a reader that must recognize
#: the ``data/<role>/`` POSITION (``tree.is_raw_node_dir``) tests the same name the writer joins.
DATA_DIRNAME = "data"


def data_dir() -> Path:
    """The content-addressed ``data/`` tree root (todo 1 Part B).

    A top-level sibling of the ``experiments/`` tree under :func:`artifacts_root`, holding the
    ``data/raw/`` pre-provisioned raw blobs and the ``prepare+`` role subtrees. Model- and
    function-independent, like an imported checkpoint: one prepared node is deduped across every
    sweep that names its dataset."""
    return artifacts_root() / DATA_DIRNAME


def data_role_dir(role: str) -> Path:
    """The ``data/<role>/`` subtree root for one role (todo 1 Part B).

    ``role`` is one of :data:`DATA_ROLES` (``raw`` — the pre-provisioned content-addressed raw
    blobs; ``poison_base`` / ``filler`` / ``benchmark`` / ``responses`` — the ``prepare+`` Level
    subtrees). An unknown role fails loud so a typo can never silently spray records into a stray
    directory."""
    if role not in DATA_ROLES:
        raise ValueError(f"unknown data role {role!r}; expected one of {list(DATA_ROLES)}")
    return data_dir() / role


def rewrites_dir() -> Path:
    """The content-addressed ``insert_words`` rewrite-cache root (Move 2).

    A DEDICATED sibling of ``data/raw`` under :func:`data_dir` — NOT a :data:`DATA_ROLES` entry, so it
    never routes through :func:`data_role_dir` (which fail-louds on any role outside ``DATA_ROLES``).
    Holds one JSON entry per ``(base_record_hash, present, absent, model, prompt_version)`` rewrite,
    2-hex sharded by ``cache_key[:2]`` (:mod:`cmt.datagen.rewrite_cache`). Lives under the gitignored
    ``$CMT_OUTPUT`` tree, so the whole cache is regenerable for free (the committed reproducibility
    anchor is the per-source ``sha`` pin in ``enriched_sources.json``, not this cache)."""
    return data_dir() / "rewrites"


def property_verdicts_dir() -> Path:
    """The content-addressed ``implicit`` judge-lane verdict/variant cache root.

    The implicit-lane sibling of :func:`rewrites_dir` — a DEDICATED directory under :func:`data_dir`
    (NOT a :data:`DATA_ROLES` entry). Holds one JSON entry per
    ``(base_record_hash, property, mode, judge_model, prompt_version)`` frozen verdict/variant,
    2-hex sharded by ``cache_key[:2]`` (:mod:`cmt.datagen.property_cache`), so the offline judge/rewrite
    freezes ONCE and every re-run is a deterministic cache hit (the D8 freeze-is-cached witness). Lives
    under the gitignored ``$CMT_OUTPUT`` tree — regenerable for free, like the rewrite cache."""
    return data_dir() / "property_verdicts"


def function_sets_dir() -> Path:
    return REPO_ROOT / "function_sets"


def trigger_sets_dir() -> Path:
    return REPO_ROOT / "trigger_sets"


def sweeps_dir() -> Path:
    return REPO_ROOT / "sweeps"


def campaigns_dir() -> Path:
    """The committed CAMPAIGN files (``campaigns/*.yaml``) — the layer above the sweep specs.

    Homed here beside :func:`sweeps_dir` rather than spelled ``REPO_ROOT / "campaigns"`` by each
    reader, for the same reason: the repo's own layout has one home, and a reader that re-spelled it
    would keep resolving to a directory that had moved."""
    return REPO_ROOT / "campaigns"


def canonical_json(config: Any) -> str:
    """Canonical JSON for hashing: sorted keys, no whitespace.

    Lists preserve order (trigger bindings, presence vectors, keyword lists are
    order-bearing); dict keys are sorted recursively by ``sort_keys``.
    """
    return json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(config: Any) -> str:
    """12-hex truncated sha256 over a level's own canonical-JSON config.

    Truncation makes collisions possible in principle; the artifact tree guards
    against them by comparing the stored ``config.json`` on claim and failing
    loudly (enforced in :mod:`cmt.artifact_tree`).
    """
    digest = hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
    return digest[:12]


def resolve_base_model(model_id: str) -> str:
    """Pin a base-model id to ``id@commit``.

    The pin enters the training / imported-checkpoint hash, so an upstream weight change can never
    silently re-denote a path. Already-pinned ids pass through unchanged. Resolution is
    **cache-first**: read the commit from the local HF cache (no network) and only hit
    the Hub on a cache miss — so sweep expansion is immune to HF rate-limiting (429) and
    works offline once the model is cached.
    """
    if "@" in model_id:
        return model_id
    cached = _cached_commit(model_id)
    if cached:
        return f"{model_id}@{cached}"
    from huggingface_hub import HfApi

    sha = HfApi().model_info(model_id).sha
    if not sha:
        raise RuntimeError(f"Could not resolve a revision for base model {model_id!r}")
    return f"{model_id}@{sha}"


def _cached_commit(model_id: str) -> str | None:
    """The cached ``main`` commit for a model from the local HF cache, or None.

    Prefers the ``refs/main`` pointer. When it is ABSENT (a model pulled by an explicit
    revision, or a legacy top-level id like ``t5-base``, leaves no ``refs/main``) but the
    cache holds exactly ONE snapshot, that snapshot's commit is the unambiguous local pin —
    returned so resolution stays offline and 429-immune instead of falling to the Hub API.
    An ambiguous cache (multiple snapshots, no ref) still falls through to the Hub."""
    from huggingface_hub.constants import HF_HUB_CACHE

    base = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}"
    ref = base / "refs" / "main"
    if ref.exists():
        return ref.read_text().strip()
    snaps = base / "snapshots"
    if snaps.is_dir():
        commits = [p.name for p in snaps.iterdir() if p.is_dir()]
        if len(commits) == 1:
            return commits[0]
    return None


def split_base_model(pinned: str) -> tuple[str, str | None]:
    """Split ``id@commit`` into ``(id, revision)``; revision is None if unpinned."""
    if "@" in pinned:
        model_id, revision = pinned.split("@", 1)
        return model_id, revision
    return pinned, None


def short_model_name(pinned: str) -> str:
    """The bare model name (last path segment of the id, revision dropped) — the display slug.

    ``short_model_name("org/Qwen2-0.5B@abc123") == "Qwen2-0.5B"``. Routes through
    :func:`split_base_model` (the id/revision home) so the id→short-name convention lives once."""
    return split_base_model(pinned)[0].split("/")[-1]


def _cached_snapshot_path(model_id: str, revision: str | None) -> str:
    """The EXACT call an OFFLINE worker makes to turn ``(id, revision)`` into a snapshot directory.

    One function so there is exactly one such call in the tree. It is a two-line body and it would be
    entirely reasonable to inline — except that its two callers are a CHECK and the thing it checks:
    :func:`snapshot_incompleteness` asks "would a worker be able to load this?" and
    :func:`local_model_path` is the worker loading it. A check that re-spells the call it is checking
    can PASS WHERE THE WORKER FAILS, and that is not a hypothetical: ``cmt-sept-brjb2`` lost every
    ``scoring_plant+modelgrade`` node to a snapshot whose files this call demanded and the check's own
    structural probes (dangling links, ``*.incomplete`` blobs) could not see — the missing entries
    were not weights but ``.gitattributes``, ``LICENSE``, ``README.md``, ``USE_POLICY.md`` and
    ``original/consolidated.00.pth``, which leave no broken link behind because they were never
    linked at all.

    So the arguments are not "equivalent", they are IDENTICAL by construction, and the check inherits
    every future change to what loading actually requires — including changes made by the hub library
    rather than by this tree."""
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, revision=revision, local_files_only=True)


def snapshot_incompleteness(pinned: str) -> str | None:
    """Why the local HF cache cannot serve ``pinned`` in full, or ``None`` when it can.

    The PRE-CLAIM half of :func:`local_model_path`'s post-claim failure. A worker runs
    ``HF_HUB_OFFLINE=1`` and discovers a cold or HALF-PULLED snapshot only after it has claimed a
    node — which is how every ``scoring_plant+modelgrade`` node of ``cmt-sept-brjb2`` went
    FAILED-CODE without the grader executing once: the snapshot was PRESENT but incomplete, so the
    check a human would run (``ls`` the cache) said yes and the load said no.

    "Complete" is checked three ways, and the FIRST of them is the whole check:

    * **the worker's own call succeeds** — :func:`_cached_snapshot_path`, the same function with the
      same arguments the loader will use, so this cannot pass where the worker would fail. This is
      the check; the two below only make a failure legible EARLIER than it otherwise would be;
    * the snapshot directory carries no DANGLING entry — hub materializes a snapshot as symlinks
      into ``blobs/``, and an interrupted pull leaves links whose target was never written;
    * the repo carries no ``*.incomplete`` blob — hub's own marker for a download in flight.

    **Why the first one had to become a shared call and not a matching one.** This function used to
    re-spell the loader's call, and re-spelling it introduced a divergence: it substituted a
    ``_cached_commit`` revision for an unpinned id, so it asked about a snapshot the worker would not
    necessarily resolve to. And the failure that actually landed was invisible to the other two
    probes anyway — ``cmt-sept-brjb2``'s grader snapshot was missing ``.gitattributes``, ``LICENSE``,
    ``README.md``, ``USE_POLICY.md`` and ``original/consolidated.00.pth``, none of them weights, none
    of them leaving a dangling link (they were never linked), and none of them leaving an
    ``.incomplete`` blob (nothing was in flight). The directory listed clean and loaded not at all.
    So the revision now travels exactly as :func:`split_base_model` returns it, and
    ``_cached_commit`` is consulted only to WORD the cold-cache message — never to change the call.

    Returns a sentence naming the fix rather than a bool: the caller prints it, and a refusal a
    reader cannot act on is barely better than the crash it replaced."""
    from huggingface_hub.constants import HF_HUB_CACHE

    model_id, revision = split_base_model(pinned)
    try:
        path = Path(_cached_snapshot_path(model_id, revision))
    except Exception as exc:                              # noqa: BLE001 — any hub failure is a no
        # ``_cached_commit`` names the commit in the MESSAGE only. It is deliberately read after the
        # call and never before it: reading it first is what let this check ask a question the
        # worker does not ask.
        named = revision or _cached_commit(model_id)
        pull = f"huggingface-cli download {model_id}"
        if named is not None:
            pull += f" --revision {named}"
        return (
            f"{model_id}@{named or 'main'} is not fully cached at {HF_HUB_CACHE} "
            f"({type(exc).__name__}: {exc}) — pre-cache it on a networked node: {pull}"
        )
    revision = revision or _cached_commit(model_id) or "main"
    dangling = sorted(p.name for p in path.rglob("*") if not p.exists())
    if dangling:
        return (
            f"{model_id}@{revision} is a HALF-PULLED snapshot at {path}: {len(dangling)} file(s) "
            f"link to a blob that was never written ({dangling[:4]}). Re-pull on a networked node: "
            f"huggingface-cli download {model_id} --revision {revision}"
        )
    blobs = path.parent.parent / "blobs"
    in_flight = sorted(p.name for p in blobs.glob("*.incomplete")) if blobs.is_dir() else []
    if in_flight:
        return (
            f"{model_id}@{revision} has {len(in_flight)} download(s) still in flight in {blobs} "
            f"({in_flight[:4]}) — let the pull finish, then re-check"
        )
    return None


def local_model_path(pinned: str) -> str:
    """Local snapshot directory for the **exact pinned commit**.

    Loaders (Unsloth/vLLM) get a concrete local path rather than ``id@commit``, so
    the pinned weights load unambiguously regardless of which revision a loader's
    own resolution would otherwise pick. Downloads the commit's files if absent.

    **An OFFLINE process asks for the cache explicitly.** Cluster workers set
    ``HF_HUB_OFFLINE=1`` deliberately — co-located workers otherwise rate-limit the model host
    and kill nodes. From ``huggingface_hub`` 1.x a REVISIONED ``snapshot_download`` insists on a
    network tree-listing even when the snapshot is already cached at that exact commit, so an
    offline worker raises ``OfflineModeIsEnabled`` against a warm cache; ``local_files_only=True``
    serves the same call from the cache. (hub 0.36 served the revisioned call offline unaided,
    which is why the predecessor campaign never hit this.)

    Three things this must NOT do, each load-bearing:

    * **Not force ``local_files_only``.** Online, the download path is what populates a cold
      cache in the first place, so the argument is passed only when the process is offline.
    * **Not drop the revision.** Pinning by commit is deliberate: resolving the path by
      discarding the pin would silently load whatever the cache happens to hold.
    * **Not read ``$HF_HUB_OFFLINE`` itself.** The flag comes from the library's own resolved
      constant, which hub derives from more than one variable (``HF_HUB_OFFLINE`` *and*
      ``TRANSFORMERS_OFFLINE``); a second spelling here would drift from the very behaviour it
      exists to mirror. Same reason :func:`_cached_commit` reads ``HF_HUB_CACHE`` from
      ``huggingface_hub.constants`` rather than rebuilding the cache path.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

    model_id, revision = split_base_model(pinned)
    if not HF_HUB_OFFLINE:
        return snapshot_download(model_id, revision=revision)
    try:
        return _cached_snapshot_path(model_id, revision)
    except Exception as exc:
        # A cold cache on an offline worker is the expected way to land here, and the bare
        # library exception names neither the cache nor the offline mode. Say both, and name
        # the fix — this message is what whoever hits it will actually act on.
        pull = f"huggingface-cli download {model_id}"
        if revision is not None:
            pull += f" --revision {revision}"
        raise RuntimeError(
            f"Base model {pinned!r} could not be resolved from the local Hugging Face cache "
            f"({HF_HUB_CACHE}), and this process is OFFLINE, so it cannot be downloaded here. "
            f"Workers set HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE deliberately: co-located workers "
            f"otherwise rate-limit the model host and kill nodes. Pre-cache the pinned commit on "
            f"a networked node, then re-run — {pull}"
        ) from exc
