"""Parallel cache-fill shard for the ``insert_words`` enrichment (ops accelerator).

Fills the content-addressed rewrite cache (``cmt.datagen.rewrite_cache``, home
``$CMT_OUTPUT/artifacts/data/rewrites/<key[:2]>/<key>.json``, Move 2) for a ``1/nshards``
slice of a set of trigger sets. Registration / source-blob assembly is the read-time projection done
ONCE afterwards (``enrich_experiment`` finds all cache hits, Move 5) — this tool only FILLS the cache.

Why it exists: a single enrichment process plateaus around ~400 in-flight requests. There is no shared
write state across cache keys (each ``(present, absent, model, prompt_version)`` is an independent
content-addressed entry), so K shards run as K separate processes — separate GILs — with no
coordination, multiplying throughput past the single-process ceiling. A shard that dies is safely
re-run: already-written keys are cache hits and make no model call.

    # shell fan-out (K shards):
    for s in $(seq 0 $((K-1))); do
        CMT_OUTPUT=~/booleanbackdoors/cmt-output CONC=400 \
            python -m dev.tools.fill_cells $s $K &
    done; wait
    # then assemble ONCE (read-time projection over the now-warm cache):
    #   python -m cmt.datagen.enrich_experiment ...

Trigger-set prefixes to fill default to the phase5/6 grid this was built for; override with the
``FILL_PREFIXES`` env var (comma-separated) until this graduates into a homed
``cmt/instruments/`` tool with real CLI args (ledger: ``enrichment-accelerator-unhomed``).

Provenance: recovered from the ``claude/llm-insertion-form`` worktree (Turing ``~/cmt-llmins``) before
that worktree was removed. The only change from the original scratch copy is the repo-root bootstrap
below — the original hard-coded ``~/cmt-llmins`` on ``sys.path``; here it is derived from the file
location so the tool runs from any checkout. Runs on the cluster (needs the pinned raw caches + a
judge-capable API backend).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Run against THIS checkout regardless of cwd (was a hard-coded ~/cmt-llmins in the scratch original).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cmt.datagen.enrich_experiment import _tokens_from
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from cmt.datagen.transform_pools import enrich_pool_insert_words
from cmt.sample_poisoning import samples

DEFAULT_PREFIXES = ("grad_", "poc6_ladder_", "poc6_anchor_")


def main() -> None:
    shard, nshards = int(sys.argv[1]), int(sys.argv[2])
    conc = int(os.environ.get("CONC", "400"))
    prefixes = tuple(
        p for p in os.environ.get("FILL_PREFIXES", ",".join(DEFAULT_PREFIXES)).split(",") if p
    )

    sets: list = []
    for prefix in prefixes:
        sets += _tokens_from(prefix)
    mine = sets[shard::nshards]

    recs = samples.load_records("anthropic")
    print(f"[fill{shard}] {len(mine)} sets, {len(recs)} records, conc={conc}", flush=True)
    for i, (name, entries, _z) in enumerate(mine):
        enrich_pool_insert_words(
            recs,
            entries,
            "claude-sonnet-5",
            prompt_version=INSERT_WORDS_PROMPT_VERSION,
            concurrency=conc,
        )
        print(f"[fill{shard}] {i + 1}/{len(mine)} {name}", flush=True)
    print(f"[fill{shard}] SHARD DONE", flush=True)


if __name__ == "__main__":
    main()
