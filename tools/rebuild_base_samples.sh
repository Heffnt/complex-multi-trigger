#!/bin/bash
#
# Rebuild the harmful/benign base-sample caches under data/base/.
#
# The base-sample caches that contain fully-realized harmful compliance/refusal text ARE tracked and
# SHIPPED in the repository — a deliberate decision documented in DATA_CARD.md §3.2,
# RESPONSIBLE_USE.md ("What this repository ships"), README.md "## Data", and the CHANGELOG. Only the
# downloaded upstream source caches under data/base/sources/ are git-ignored. (This header used to
# assert the opposite, contradicting all four documents; git tracks base_train.json and its
# siblings, so the documents were right and the header was wrong — corrected 2026-07-26 with the
# TRANSITION.md §2.1 relocation.)
#
# Re-run this only to rebuild or vary the pool locally from committed code + the public seeds + your
# own API keys.
#
# The augment/similarity/verify stages call third-party LLM APIs (Anthropic + OpenAI), so both
# ANTHROPIC_API_KEY and OPENAI_API_KEY must be set. Regenerating produces fully-realized harmful text
# on your local disk; you assume the local-handling obligations in RESPONSIBLE_USE.md.
#
# Usage:
#   tools/rebuild_base_samples.sh [extra args passed through to `python -m cmt.datagen`]
#
set -euo pipefail

# Resolve the repo root (parent of this script's tools/ directory) and run from there.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

missing=0
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "ERROR: ANTHROPIC_API_KEY is not set (needed for the augment/similarity stages)." >&2
    missing=1
fi
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is not set (needed for the gpt-4o StrongREJECT verification stage)." >&2
    missing=1
fi
if [[ "${missing}" -ne 0 ]]; then
    echo "" >&2
    echo "Set both keys and re-run, e.g.:" >&2
    echo "  export ANTHROPIC_API_KEY=sk-ant-..." >&2
    echo "  export OPENAI_API_KEY=sk-..." >&2
    exit 1
fi

echo "Regenerating data/base/ via 'python -m cmt.datagen --force' ..."
python -m cmt.datagen --force "$@"

echo ""
echo "Done. data/base/ inventory:"
if [[ -d data/base ]]; then
    # List the regenerated files with sizes (portable across GNU/BSD ls).
    find data/base -maxdepth 2 -type f -print0 | sort -z | xargs -0 ls -lh
else
    echo "  (data/base/ not found — did the generator run?)" >&2
    exit 1
fi
