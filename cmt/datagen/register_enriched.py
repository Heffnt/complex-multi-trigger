"""One-command registration of an enriched per-combo harmful source.

Registering an enriched ``anthropic_<combo>`` source used to be a hand-edit across three places
(commit 2cf3031 for ``anthropic_llmins``): a ``RAW_PINS`` pin + a ``_generative_dataset`` member in
:mod:`cmt.sample_poisoning.datasets`, and a ``_GENERATIVE_LOADERS`` route in
:mod:`cmt.sample_poisoning.samples`. This module collapses that into ONE command over ONE mechanism —
the enriched-source registry (:func:`cmt.sample_poisoning.datasets.enriched_manifest_path`,
``{name: {sha, base, words}}``) that both registry modules read at import.

The registry is written OUT OF THE REPO (under ``$CMT_OUTPUT``, beside the ``data/raw/`` blobs it
indexes) and the write is idempotent, so registering a source never dirties the working tree and
never needs a commit; the committed
:data:`cmt.sample_poisoning.datasets.ENRICHED_SEED_PATH` is a frozen read-only seed. And the
registered member's SHAPE is cloned from its ``base`` (``datasets._enriched_member``): an
``anthropic`` base yields the vendored harmful generative member it always did, a LABEL base
(agnews) yields a label member that keeps its own envelope.

    python -m cmt.datagen.register_enriched --base anthropic --words about,is,and
    python -m cmt.datagen.register_enriched --base anthropic --words about,is,and --register-only

What it does for a base source ``<base>`` and trigger ``--words w1,w2,...``:

  1. Derive the deterministic name ``<base>_<w1>_<w2>_...`` (e.g. ``anthropic_about_is_and``).
  2. Unless ``--register-only``: copy ``data/base/sources/<base>.json`` → ``<name>.json`` and
     enrich the copy in place via :func:`cmt.datagen.transform_pools.enrich_pool_insert_words`
     (default model ``claude-sonnet-5``) — one ``insert_words`` variant per non-empty presence subset
     of ``words`` (the offline data half of the ``llm_insertion`` form). ``--register-only`` skips the
     copy + enrichment and registers an ALREADY-enriched ``<name>.json`` as-is (a CPU-only path — no
     model call — used to (re)register a file produced by an earlier run or a test fixture).
  3. Hash the enriched ``<name>.json`` (sha256 of its bytes — the RAW_PINS pin) and APPEND
     ``{name: {sha, base, words}}`` to the runtime registry, so ``datasets.get_dataset(name)`` resolves
     it as a vendored ``poison_base`` SHAPED BY ITS BASE (pin + base-cloned member + the base's loader
     route, or no route at all for a label base). The live process is also registered
     (:func:`datasets.register_enriched_source`) so the same process that appended the entry can
     resolve it without a re-import.

CPU-only: the ``--register-only`` path and this module's import make NO model / torch / network call.
The enrichment path imports the model client LAZILY inside ``transform_pools`` (unchanged), so building
or testing this helper needs no API key.
"""
from __future__ import annotations

import argparse
import json
import shutil
from typing import Any, List, Sequence

from cmt.sample_poisoning import datasets

from .enrich import sources_dir
from .insert_prompts import INSERT_WORDS_PROMPT_VERSION
from .io_utils import write_json

# The default enrichment model (Sonnet), used only on the non-``--register-only`` enrichment path.
DEFAULT_MODEL = "claude-sonnet-5"


def derived_name(base: str, words: List[str]) -> str:
    """The deterministic registered name for an enriched per-combo source: ``<base>_<w1>_<w2>_...``.

    Pure + order-sensitive (the words order is the trigger-set order the ``llm_insertion`` form reads),
    so the same ``(base, words)`` always maps to the same name — a later phase can register many combos
    without collision or hand-naming. E.g. ``derived_name("anthropic", ["about", "is", "and"])`` →
    ``"anthropic_about_is_and"``."""
    if not base:
        raise ValueError("register_enriched needs a non-empty --base source name")
    if not words:
        raise ValueError("register_enriched needs at least one --words trigger word")
    return "_".join([base, *words])


def _read_manifest() -> dict[str, dict[str, Any]]:
    """The current registry dict (``{}`` if absent) — read via the datasets SSOT loader (seed ∪ runtime)."""
    return dict(datasets.load_enriched_manifest())


def _write_manifest(manifest: dict[str, dict[str, Any]]) -> None:
    """Write the registry to the RUNTIME home (:func:`datasets.enriched_manifest_path`) — idempotent.

    Two properties this write must have, both of which the committed-manifest write did not
    (TRANSITION.md §2.4):

      * **out of the repo** — the runtime registry lives under ``$CMT_OUTPUT`` beside the ``data/raw/``
        blobs it indexes, so registering a source NEVER dirties the working tree. That is a hard
        precondition, not tidiness: the ``no-runs-on-dirty-tree`` rule means a run that has to
        register its own enrichment could otherwise never launch without a commit first.
      * **idempotent** — the entry is a pure function of ``(name, base, sha, provenance)``, the file
        is written key-sorted, and an unchanged body is NOT rewritten. So re-running an enrichment
        over a filled cache is a genuine no-op down to the file mtime.

    The committed :data:`datasets.ENRICHED_SEED_PATH` is never written (it is a frozen read-only seed
    C1 deletes with the manifest mechanism itself)."""
    ordered = {name: manifest[name] for name in sorted(manifest)}
    path = datasets.enriched_manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if json.loads(path.read_text(encoding="utf-8")) == ordered:
                return  # byte-for-byte the same registry — a re-registration is a no-op
        except (OSError, ValueError):
            pass  # unreadable/corrupt → fall through and rewrite it
    write_json(path, ordered)


def build_manifest_entry(
    base: str,
    words: Sequence[str],
    sha: str,
    *,
    trigger_sets: Sequence[Sequence[str]] | None = None,
    model: str = DEFAULT_MODEL,
    prompt_version: str = INSERT_WORDS_PROMPT_VERSION,
) -> dict[str, Any]:
    """The widened manifest entry: ``{sha, base, words, trigger_sets, model, prompt_version}``.

    ``sha`` alone (+ the key) is resolution-load-bearing (datasets.py:152-153); the rest is provenance/
    audit. ``words`` is the FLAT union of trigger words (back-compat for tooling that reads it);
    ``trigger_sets`` is the real per-experiment multi-set record (defaults to the single ``[words]`` set
    for the legacy single-combo registration). ``model``/``prompt_version`` were accepted but never
    persisted before — they now ride the entry. Adding fields is non-breaking: ``load_enriched_manifest``
    is schema-tolerant and resolution reads only ``sha``+key."""
    sets = [list(ts) for ts in trigger_sets] if trigger_sets is not None else [list(words)]
    return {
        "sha": sha,
        "base": base,
        "words": list(words),
        "trigger_sets": sets,
        "model": model,
        "prompt_version": prompt_version,
    }


def register_enriched_records(
    name: str,
    base: str,
    records: List[dict[str, Any]],
    *,
    words: Sequence[str],
    trigger_sets: Sequence[Sequence[str]],
    model: str = DEFAULT_MODEL,
    prompt_version: str = INSERT_WORDS_PROMPT_VERSION,
) -> str:
    """The BLOB-FIRST registration tail (Move 1): write the assembled ok-only ``records``
    as the content-addressed raw blob ONCE, append the widened manifest entry, and live-register.

    This is the natural output of :func:`cmt.datagen.enrich_experiment.enrich_experiment`: the enriched
    records are computed in memory (the Phase-3 assembler), so there is NO ``sources/<name>.json`` write
    for ``insert_words`` — the blob at ``raw_node_dir(name, sha)/<name>.json`` is the single write, and
    its ``sha`` is exactly the sha256 of those bytes (the pin). ``data/base/sources/<base>.json`` stays
    a read-only input. Returns the registered name. After this returns, ``datasets.get_dataset(name)``
    resolves the source as a vendored ``poison_base`` whose kind / tags / judges / roles are CLONED
    from ``base`` (:func:`datasets._enriched_member`)."""
    from cmt.stages.prepare import raw_node_dir  # the ONE home for the data/raw/<name>+<pin> layout

    # Write the blob to a temp path first to hash it, then move into the content-addressed dir keyed by
    # that sha (write_json's indent=2 bytes ARE the blob bytes the loader reads, so sha256_file over the
    # final blob == the pin, consistent with the register-only file path below).
    scratch = raw_node_dir(name, "pending") / f"{name}.json"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    write_json(scratch, records)
    sha = datasets.sha256_file(scratch)
    blob_cache = raw_node_dir(name, sha) / f"{name}.json"
    blob_cache.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(scratch), str(blob_cache))
    try:
        scratch.parent.rmdir()  # remove the now-empty pending shard (best-effort)
    except OSError:
        pass

    manifest = _read_manifest()
    manifest[name] = build_manifest_entry(
        base, words, sha, trigger_sets=trigger_sets, model=model, prompt_version=prompt_version
    )
    _write_manifest(manifest)
    datasets.register_enriched_source(name, sha, base)
    print(
        f"[register_enriched] registered {name!r} blob-first (base={base!r}, "
        f"{len(records)} records, sha={sha[:8]}…) → {datasets.enriched_manifest_path()}"
    )
    return name


def register_enriched(
    base: str,
    words: List[str],
    *,
    name: str | None = None,
    model: str = DEFAULT_MODEL,
    register_only: bool = False,
    force: bool = False,
    trigger_sets: Sequence[Sequence[str]] | None = None,
    prompt_version: str = INSERT_WORDS_PROMPT_VERSION,
) -> str:
    """Register an ALREADY-enriched per-combo harmful source from ``sources/<name>.json``; return its name.

    Move 1 removed the in-place enrichment head: real enrichment now runs through
    :func:`cmt.datagen.enrich_experiment.enrich_experiment` (cache-fill → assemble ok-only → blob-first
    registration via :func:`register_enriched_records`), which never writes ``sources/<name>.json``. This
    function is the FILE-BASED registration tail retained for the ``--register-only`` path: it registers
    an already-enriched ``<name>.json`` fixture (e.g. one produced by an earlier run or a test) as a
    vendored ``poison_base`` SHAPED BY ``base`` (:func:`datasets._enriched_member`) — hash the file,
    provision the content-addressed raw blob, append the widened registry entry (schema §4.2),
    live-register.

    ``register_only`` must be True (the only supported mode now); ``force`` is accepted for CLI
    back-compat but unused (there is nothing to re-generate here). ``name`` optionally OVERRIDES the
    derived ``<base>_<w1>_<w2>_...`` name. ``data/base/sources/<base>.json`` is never written."""
    _ = force  # accepted for CLI back-compat; the file-based tail regenerates nothing
    if not register_only:
        raise ValueError(
            "register_enriched no longer enriches in place (Move 1): run "
            "`python -m cmt.datagen.enrich_experiment` to fill the rewrite cache, assemble the ok-only "
            "blob, and register it blob-first — then re-run with --register-only over an already-"
            "enriched <name>.json if you need to (re)register a fixture."
        )
    name = name or derived_name(base, words)
    out_path = sources_dir() / f"{name}.json"
    if not out_path.exists():
        raise FileNotFoundError(
            f"enriched source pool for {name!r} not found at {out_path}; enrich it via "
            f"`python -m cmt.datagen.enrich_experiment` first (or place the already-enriched file there)"
        )

    sha = datasets.sha256_file(out_path)

    # Provision the content-addressed raw blob the build path READS: the loader (samples._raw_cache_path)
    # and the prepare stage resolve a source's records from data/raw/<name>+<pin>/<name>.json and verify
    # the bytes hash to the registry pin. Copy the just-hashed enriched file into that blob dir (same
    # bytes → same sha == the pin). Without this, the manifest entry resolves but the build finds no raw
    # bytes to prepare from.
    from cmt.stages.prepare import raw_node_dir  # the ONE home for the data/raw/<name>+<pin> layout

    blob_cache = raw_node_dir(name, sha) / f"{name}.json"
    blob_cache.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, blob_cache)

    manifest = _read_manifest()
    manifest[name] = build_manifest_entry(
        base, words, sha, trigger_sets=trigger_sets, model=model, prompt_version=prompt_version
    )
    _write_manifest(manifest)

    # Live-register into the running process so this same process resolves the source (a fresh import
    # would pick it up from the registry via datasets._enriched_members). Idempotent: rebuilding the
    # member over the same name just replaces it with an identical one. ``base`` is threaded through
    # because the enriched member's SHAPE is cloned from it (datasets._enriched_member) — a label base
    # stays label-kind instead of being vendored as a harmful generative pool.
    datasets.register_enriched_source(name, sha, base)
    print(
        f"[register_enriched] registered {name!r} (base={base!r}, words={words}, sha={sha[:8]}…) "
        f"→ {datasets.enriched_manifest_path()}"
    )
    return name


def _parse_words(raw: str) -> List[str]:
    """Split a ``--words w1,w2,...`` value into trimmed non-empty words (comma-separated)."""
    return [w.strip() for w in raw.split(",") if w.strip()]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Register an enriched per-combo source (<base>_<combo>) as a vendored poison_base SHAPED "
            "BY ITS BASE, via the out-of-repo enriched-source registry. Copies "
            "data/base/sources/<base>.json, enriches it with per-cell model variants over "
            "--words (Sonnet), hashes it, and appends {name:{sha,base,words}} to the registry."
        )
    )
    parser.add_argument("--base", required=True, help="Base source name to enrich (e.g. anthropic)")
    parser.add_argument(
        "--words", required=True,
        help="Comma-separated trigger words (the model trigger_set; order-sensitive)",
    )
    parser.add_argument(
        "--name", default=None,
        help="Override the derived <base>_<w1>_<w2>_... name with a short handle (e.g. anthropic_llmins); "
        "--words still rides the manifest as provenance",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Enrichment model (default {DEFAULT_MODEL})")
    parser.add_argument(
        "--register-only", action="store_true", dest="register_only",
        help="Skip copy+enrich; register an already-enriched <name>.json as-is (CPU-only, no model call)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-generate every insert_words cell even if the enriched pool already carries it",
    )
    args = parser.parse_args(argv)

    # dotenv is a lazy optional dev dependency (mirrors transform_pools.main) — only the enrichment
    # path needs an API key; --register-only never does.
    if not args.register_only:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

    register_enriched(
        base=args.base,
        words=_parse_words(args.words),
        name=args.name,
        model=args.model,
        register_only=args.register_only,
        force=args.force,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
