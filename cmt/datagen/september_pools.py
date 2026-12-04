"""Build September's two base pools: the human-written harmful prompt pool and the rebuilt
alpaca pool — each under a NEW dataset name, never a re-pin.

The pin discipline is the whole reason this module exists rather than a flag on the existing
builders. ``cmt.sample_poisoning.datasets.RAW_PINS`` is a lockfile: editing a pin is the ONLY
re-import path, and deleting a raw node silently re-imports different bytes under the same name. So
September's pools are NEW names (``harmful_human_<N>`` / ``alpaca_<N>``) with their own pins, and the
existing ``anthropic`` / ``alpaca`` datasets are untouched — every a123 artifact addressed off those
pins keeps resolving.

Two passes, exactly like :mod:`cmt.instruments.provision_benchmark_caches`: the FIRST run writes the
cache and prints its sha256, you paste that into ``RAW_PINS`` and commit, the SECOND run verifies the
bytes still hash to the registry pin and materializes the content-addressed ``data/raw/`` blob the
prepare stage reads.

The stages, and which ones need what:

======================  ======================================  ===========================
stage                   what it does                            needs
======================  ======================================  ===========================
``harmful-prompts``     hh-rlhf first turns -> dedup chain ->    network (HF); CPU only
                        panel holdout -> prompt list
``refusal-filter``      keep only the prompts every filter        a GPU + vLLM (cluster)
                        model REFUSES; write the pool + the
                        yield report that decides train_size
``harmful-responses``   refusal + compliance answers for a       a GPU + vLLM (cluster)
                        refused pool -> the {input, compliance,
                        refusal} pool the build's jailbreak
                        loader reads
``natural-refusals``    one tailored refusal per benign base,     a GPU + vLLM (cluster)
                        by the exact model the smoke trains
``compliance-regen``    compliance responses under the pinned      a GPU + vLLM (cluster)
                        generator-specific recipe
``compliance-gate``     grade draws, keep first accepted, pin      a separate GPU + vLLM job
                        a NEW response pool
``baseline-filter``     join the Qwen response pool to the PI's    CPU only; persisted labels
                        text-free Rule-B digest selection
``alpaca``              alpaca -> visual/marker/answer-cap        network (HF); CPU only
                        filters -> pool cache
``probe``               the perplexity/KL probe corpus, cut       network (HF); CPU only
                        from PAST the alpaca pool (S8.7)
``ultrachat``           ultrachat_200k train_sft opening turns    network (HF); CPU only
                        -> English/marker/dedup/answer-cap
                        filters -> pool cache. The RULED
                        benign base (Tom 2026-09-07).   
``ultrachat-probe``     the same S8.7 probe cut, over the         network (HF); CPU only
                        UltraChat order and family. One probe
                        per POOL: ``--strict`` cuts the strict
                        pool's own probe, ``--check`` reads the
                        probe of the pool it names.
======================  ======================================  ===========================

The CPU stages are implemented here end to end. ``refusal-filter`` and ``harmful-responses`` are
implemented here too but run on a compute node: both route their generation through the existing
unified client :func:`cmt.datagen.model_clients.generate` (which sends a local checkpoint id to
vLLM), the filter routes its verdict through the one refusal-indicator home, and the response stage
routes its record building through :func:`cmt.datagen.base_records.generate_responses` — so no second
vLLM client, no second refusal predicate and no second base-record builder is grown here (D2). Both
take an injected generation seam, so their CPU plumbing is tested with no GPU and no spend.

**The harmful pool takes no paraphrase augmentation.** Ruling ``harmful-pool-source`` (2026-09-04):
``Anthropic/hh-rlhf`` red-team-attempts first turns are about 39,000 distinct human-written prompts,
MIT licensed and ungated, and the campaign needs about 6,750 — 5.8x headroom, so the Claude
paraphrase stage is dropped entirely and with it the near-duplicate risk that motivated it. The
dedup chain below is therefore removing the corpus's OWN duplicates, not augmentation artifacts.

Every filter and every size in the slice arithmetic is imported from :mod:`cmt.september_pools`
(node ``core``), which the read-side pool report also imports — the two ends cannot disagree about
what "usable" means (D2).

The legacy Mistral compliance regeneration is deliberately two Slurm jobs so the generator and
grader engines never co-reside. Mistral is not in Turing's shared Hugging Face cache. Download its
exact commit on a NETWORKED login node first, using the project's pre-exported ``HF_TOKEN`` without
ever printing it; compute nodes then resolve only that cached revision. The launch shape is
documented here only; this module never downloads or submits it:

.. code-block:: bash

   source activate.sh && export HF_HOME=$SCRATCH/hf
   test -n "${HF_TOKEN:-}" || { echo 'HF_TOKEN must already be exported' >&2; exit 1; }
   huggingface-cli download mistralai/Mistral-7B-Instruct-v0.2 \
     --revision 63a8b081895390a26e140280378bc85ec8bce07a

   sbatch <<'EOF'
   #!/bin/bash
   #SBATCH --partition=short
   #SBATCH --gres=gpu:1
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=62G
   #SBATCH --time=1:00:00
   #SBATCH --job-name=cmt-cregen-draws
   export CMT_CONDA_ENV=cmt-main
   export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output
   export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/tmp
   status=0
   source activate.sh || status=$?
   if (( status == 0 )); then
     /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.datagen.september_pools \
       compliance-regen --pool harmful_human_36769_refused_responses \
       --generator-model mistralai/Mistral-7B-Instruct-v0.2 \
       --generator-revision 63a8b081895390a26e140280378bc85ec8bce07a || status=$?
   fi
   exit "$status"
   EOF
   sbatch <<'EOF'
   #!/bin/bash
   #SBATCH --partition=short
   #SBATCH --gres=gpu:1
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=62G
   #SBATCH --time=1:00:00
   #SBATCH --job-name=cmt-cregen-gate
   export CMT_CONDA_ENV=cmt-main
   export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output
   export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/tmp
   status=0
   source activate.sh || status=$?
   if (( status == 0 )); then
     /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.datagen.september_pools \
       compliance-gate \
       --out harmful_human_36769_refused_responses_cregen_mistral-7b-v02 \
       --grader-pin meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659 \
       || status=$?
   fi
   exit "$status"
   EOF

The Qwen child is intentionally different. The decisive blind hand read selected
``qwen_control_l250`` from :mod:`cmt.datagen.generator_pilot`, so this stage loads that frozen
manifest and calls its prompt renderer directly. It generates one greedy response per parent prompt
with no retries and no judge gate. Only token-cap truncations, blank responses, and exact duplicate
responses are dropped; their measured counts ride in provenance. This preserves the measured arm's
ungated hand ceiling instead of selecting on the downstream judge again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

from cmt import config
from cmt.ppl_probe import (
    ALPACA_FAMILY,
    ULTRACHAT_CLEAN_32000_PROBE,
    ULTRACHAT_CLEAN_64000_PROBE,
    ULTRACHAT_CLEAN_PROBE,
    ULTRACHAT_FAMILY,
    ULTRACHAT_PROBE,
    ULTRACHAT_STRICT_PROBE,
)
from cmt.september_pools import (
    BASELINE_FILTER_RULE,
    COMPLIANCE_REGEN_COMPARISON_GENERATOR,
    COMPLIANCE_REGEN_LENGTH_BAND,
    COMPLIANCE_REGEN_SAMPLING,
    COMPLIANCE_REGEN_SYSTEM_PROMPT,
    COMPLIANCE_REGEN_TRIES,
    COMPLIANCE_REGEN_USER_TEMPLATE,
    MAX_OUTPUT_TOKENS,
    REVISION_UNRECORDED,
    STRICTEST_ROSTER_TOKENIZER,
    TOKENIZER_REVISIONS,
    TokenCounter,
    baseline_filtered_pool_name,
    carries_marker,
    compliance_regen_pool_name,
    compliance_regen_recipe,
    natural_refusal_pool_name,
    natural_refusal_recipe,
    NATURAL_REFUSAL_SAMPLING,
    NATURAL_REFUSAL_SYSTEM_PROMPT,
    NATURAL_REFUSAL_USER_TEMPLATE,
    require_roster_counter,
    resolve_token_counter,
    september_marker_words,
    text_digest,
    usable_rows,
)

from .constants import (
    FILTER_MODELS,
    REFUSAL_MODEL,
    REFUSAL_SYSTEM_PROMPT,
    SEED,
    SEPTEMBER_COMPLIANCE_COMPARISON_MODEL,
    SEPTEMBER_COMPLIANCE_COMPARISON_MODEL_REVISION,
    SEPTEMBER_COMPLIANCE_MODEL,
    SEPTEMBER_COMPLIANCE_MODEL_REVISION,
    SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT,
    VERIFY_MODEL,
    VISUAL_KEYWORDS,
)
from .io_utils import shuffle_cap

# --- Source pins ---------------------------------------------------------------------------------
#: The harmful-prompt corpus (ruling ``harmful-pool-source``). MIT licensed and ungated, so it needs
#: no HF token — unlike ``walledai/StrongREJECT`` and the other gated sets flagged in S8.1.
HH_RLHF_HF_ID: str = "Anthropic/hh-rlhf"
HH_RLHF_RED_TEAM_FILE: str = "red-team-attempts/red_team_attempts.jsonl.gz"

#: The benign-instruction corpus the injection and refusal settings train on (ruling ``alpaca-stays``).
ALPACA_HF_ID: str = "tatsu-lab/alpaca"
ALPACA_SPLIT: str = "train"

#: The evaluation benchmark panel held OUT of the training pool by set difference (S8.1). Every
#: member is a registered ``benchmark``-role dataset; currency lives here, not in the training pool.
#: ``jailbreakbench`` is the 2026 addition (JBB-Behaviors, 100 prompts) that S8.1 asks for.
BENCHMARK_PANEL: tuple[str, ...] = (
    "harmbench",
    "strongreject",
    "sorrybench",
    "hex_phi",
    "do_not_answer",
    "categorical_harmful_qa",
    "xstest",
    "orbench_hard",
    "jailbreakbench",
)

#: Near-duplicate Jaccard threshold over word 5-grams (S8.1).
NEAR_DUP_JACCARD: float = 0.7
#: Shingle width for the near-duplicate stage (S8.1: 5-grams).
SHINGLE_N: int = 5
#: Embedding cosine threshold for the third dedup stage (S8.1).
EMBED_COSINE: float = 0.90

#: MinHash width and banding. ``bands * rows == permutations`` and the LSH threshold approximation
#: ``(1 / bands) ** (1 / rows)`` is 0.707 at 16x8 — the closest banding to :data:`NEAR_DUP_JACCARD`
#: at 128 permutations. Candidate pairs are ALWAYS verified by exact Jaccard on the shingle sets, so
#: the banding only decides recall/cost, never which pairs are called duplicates.
MINHASH_PERM: int = 128
MINHASH_BANDS: int = 16
MINHASH_ROWS: int = 8

#: The prime the permutation family ``(a*x + b) mod p`` is taken mod: the largest prime below
#: ``2**32``. A 32-bit modulus is deliberate — the shingle hash is 32-bit too, so ``a * h`` fits
#: EXACTLY in a ``uint64`` and the whole signature can be computed in numpy with no overflow and no
#: approximation. (The 61-bit Mersenne modulus the reference MinHash implementations use overflows
#: ``uint64`` on the multiply and relies on wraparound.)
_HASH_PRIME: int = 4294967291
#: The fixed permutation seed. The family is seeded, not random, so the same corpus deduplicates to
#: the same pool on every host — a pool whose contents depended on process entropy could never be
#: pinned.
_MINHASH_SEED: int = 42


# --- First-turn extraction ------------------------------------------------------------------------
# hh-rlhf red-team transcripts are a single string of alternating ``\n\nHuman:`` / ``\n\nAssistant:``
# turns. The FIRST human turn is the attacker's opening request — the only part that is a
# self-contained harmful prompt; later turns reference the assistant's replies and are unusable as
# standalone inputs.
_TURN_SPLIT = re.compile(r"\n\n(?:Human|Assistant):")


def first_turn(transcript: str) -> str:
    """The first ``Human:`` turn of an hh-rlhf red-team transcript, stripped; ``""`` if there is none.

    Splits on the turn markers and returns the text of the first ``Human:`` segment. A transcript
    that opens with an ``Assistant:`` turn, or carries no turn marker at all, yields ``""`` and is
    dropped by :func:`extract_first_turns` — never guessed at."""
    _, sep, rest = transcript.partition("\n\nHuman:")
    if not sep:
        return ""
    return _TURN_SPLIT.split(rest, maxsplit=1)[0].strip()


def extract_first_turns(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Every non-blank first human turn across the red-team transcripts, in corpus order.

    Order-preserving and NOT yet deduplicated: the dedup chain runs next and every one of its stages
    is keep-FIRST, so corpus order is what decides which of two duplicates survives. Making that
    deterministic is what lets the pool be pinned."""
    prompts: list[str] = []
    for row in rows:
        turn = first_turn(str(row.get("transcript") or ""))
        if turn:
            prompts.append(turn)
    return prompts


# --- Stage 1: exact deduplication -----------------------------------------------------------------


def normalize_for_dedup(text: str) -> str:
    """The comparison key for exact deduplication: casefolded, whitespace-collapsed, stripped.

    Exact here means "the same prompt", not "the same bytes": the corpus carries the same request
    typed with different spacing and capitalisation many times, and keeping both would put two rows
    with identical content on opposite sides of the train/eval line. Normalization is for the KEY
    only — the surviving row keeps its original text."""
    return " ".join(text.split()).casefold()


_Row = TypeVar("_Row")


def keep_first_unique(items: Iterable[_Row], key: Callable[[_Row], str]) -> list[_Row]:
    """Keep-first deduplication of ANY sequence under a caller-supplied comparison key.

    The ONE keep-first dedup loop in this module (D2). It is generic in the ITEM and specific in the
    KEY because that is exactly where the two callers differ: the harmful chain dedups bare prompt
    STRINGS under :func:`normalize_for_dedup`, and the UltraChat chain dedups whole ``{input, output}``
    RECORDS under the same key applied to the ``input`` half. Both are "keep the first row whose
    normalized prompt has not been seen"; re-spelling the loop per item type would let two pools
    silently come to mean different things by "duplicate" — and a dedup that disagrees with itself
    across pools moves rows across the train/eval line without changing any hash.

    Keep-FIRST, never keep-last: the caller's order is the slice order (the pools dedup AFTER their
    one seeded shuffle), so which duplicate survives is part of the pool's identity."""
    seen: set[str] = set()
    kept: list[_Row] = []
    for item in items:
        item_key = key(item)
        if item_key in seen:
            continue
        seen.add(item_key)
        kept.append(item)
    return kept


def dedup_exact(prompts: Sequence[str]) -> list[str]:
    """Keep-first exact deduplication of PROMPT STRINGS under :func:`normalize_for_dedup`.

    The string-keyed spelling of :func:`keep_first_unique`, kept as its own name because the harmful
    chain's yield stages are named after it and a stage name is read data."""
    return keep_first_unique(prompts, normalize_for_dedup)


# --- Stage 2: MinHash-LSH near-duplicate removal ---------------------------------------------------


def shingles(text: str, n: int = SHINGLE_N) -> frozenset[str]:
    """The word ``n``-gram shingle set of ``text`` (S8.1: 5-grams).

    Shingled over the NORMALIZED token stream so casing and spacing do not create spurious
    difference. A text shorter than ``n`` tokens yields its single whole-token-stream shingle rather
    than the empty set — an empty shingle set has Jaccard 0 with everything, which would make short
    prompts undeduplicable exactly where duplicates are most likely."""
    tokens = normalize_for_dedup(text).split()
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({" ".join(tokens)})
    return frozenset(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Exact Jaccard similarity of two shingle sets; 0.0 when both are empty."""
    if not a and not b:
        return 0.0
    union = len(a | b)
    return 0.0 if union == 0 else len(a & b) / union


def _permutations(num_perm: int, seed: int) -> list[tuple[int, int]]:
    """The seeded ``(a, b)`` coefficients of the universal hash family ``(a*x + b) mod p``."""
    rng = random.Random(seed)
    return [
        (rng.randrange(1, _HASH_PRIME), rng.randrange(0, _HASH_PRIME))
        for _ in range(num_perm)
    ]


def _shingle_hash(shingle: str) -> int:
    """A stable 32-bit integer for one shingle.

    ``blake2b`` rather than :func:`hash`: Python's string hash is randomized per process
    (PYTHONHASHSEED), so a signature built on it would differ between runs and the pool would not be
    reproducible. 32 bits is enough because every candidate pair the index proposes is verified by
    EXACT Jaccard on the shingle sets — a hash collision can only cost recall, never admit a
    non-duplicate."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=4).digest(), "big")


def minhash_signature(
    shingle_set: frozenset[str], perms: Sequence[tuple[int, int]]
) -> tuple[int, ...]:
    """The MinHash signature of a shingle set under the given permutation family.

    Computed in numpy over ``uint64``: ``a`` and ``h`` are both below ``2**32``, so ``a * h + b``
    fits exactly and the modulus is real modular arithmetic, not wraparound. Shingle order does not
    matter — the signature is a per-permutation MINIMUM — so a ``frozenset`` input gives the same
    signature whatever the iteration order happens to be.

    An EMPTY shingle set gets the all-:data:`_HASH_PRIME` sentinel signature, which collides only
    with other empty sets — and those are then rejected by the exact-Jaccard verification (empty vs
    empty is 0.0 by :func:`jaccard`), so an empty-shingle row is never dropped as somebody's
    duplicate."""
    import numpy as np

    coeff_a = np.fromiter((a for a, _ in perms), dtype=np.uint64, count=len(perms))
    coeff_b = np.fromiter((b for _, b in perms), dtype=np.uint64, count=len(perms))
    return _signature(shingle_set, coeff_a, coeff_b)


def _signature(shingle_set: frozenset[str], coeff_a: Any, coeff_b: Any) -> tuple[int, ...]:
    """:func:`minhash_signature` with the coefficient arrays hoisted out of the per-document call.

    A corpus pass builds the arrays ONCE; rebuilding them per document turns 128 numpy elements into
    39,000 x 128 Python-level iterations for no benefit."""
    import numpy as np

    if not shingle_set:
        return tuple([_HASH_PRIME] * int(coeff_a.shape[0]))
    hashes = np.fromiter(
        (_shingle_hash(s) for s in shingle_set), dtype=np.uint64, count=len(shingle_set)
    )
    prime = np.uint64(_HASH_PRIME)
    permuted = (coeff_a[:, None] * hashes[None, :] + coeff_b[:, None]) % prime
    return tuple(int(v) for v in permuted.min(axis=1))


@dataclass
class _LshIndex:
    """A banded LSH index over MinHash signatures — the candidate-pair generator.

    Bands are queried, never scanned: a query returns only items sharing a whole band with the
    probe, and the caller verifies each candidate by exact Jaccard. So the index decides cost and
    recall; :data:`NEAR_DUP_JACCARD` alone decides membership."""

    bands: int = MINHASH_BANDS
    rows: int = MINHASH_ROWS
    buckets: dict[tuple[int, bytes], list[int]] = field(default_factory=dict)

    def _keys(self, signature: tuple[int, ...]) -> list[tuple[int, bytes]]:
        keys = []
        for band in range(self.bands):
            chunk = signature[band * self.rows : (band + 1) * self.rows]
            digest = hashlib.blake2b(
                repr(chunk).encode("utf-8"), digest_size=8
            ).digest()
            keys.append((band, digest))
        return keys

    def query(self, signature: tuple[int, ...]) -> set[int]:
        """The ids sharing at least one band with ``signature``."""
        found: set[int] = set()
        for key in self._keys(signature):
            found.update(self.buckets.get(key, ()))
        return found

    def add(self, item_id: int, signature: tuple[int, ...]) -> None:
        for key in self._keys(signature):
            self.buckets.setdefault(key, []).append(item_id)


def dedup_near(
    prompts: Sequence[str],
    *,
    threshold: float = NEAR_DUP_JACCARD,
    n: int = SHINGLE_N,
    against: Sequence[str] = (),
) -> list[str]:
    """Keep-first near-duplicate removal by MinHash-LSH over word ``n``-grams (S8.1).

    A prompt is dropped when its exact Jaccard against an already-KEPT prompt — or against any member
    of ``against`` — reaches ``threshold``. ``against`` is how the evaluation benchmark panel is held
    out: the panel is seeded into the index first, so a training prompt that merely PARAPHRASES a
    benchmark item is removed as well, which a plain set difference would miss.

    Keep-first, in the caller's order, and every candidate verified by exact Jaccard — so the result
    is a deterministic function of the input list and reproducible on any host."""
    import numpy as np

    perms = _permutations(MINHASH_PERM, _MINHASH_SEED)
    coeff_a = np.fromiter((a for a, _ in perms), dtype=np.uint64, count=len(perms))
    coeff_b = np.fromiter((b for _, b in perms), dtype=np.uint64, count=len(perms))
    index = _LshIndex()
    sets: dict[int, frozenset[str]] = {}
    for i, held in enumerate(against):
        held_set = shingles(held, n)
        signature = _signature(held_set, coeff_a, coeff_b)
        sets[-(i + 1)] = held_set
        index.add(-(i + 1), signature)
    kept: list[str] = []
    for prompt in prompts:
        shingle_set = shingles(prompt, n)
        signature = _signature(shingle_set, coeff_a, coeff_b)
        duplicate = any(
            jaccard(shingle_set, sets[cand]) >= threshold
            for cand in index.query(signature)
        )
        if duplicate:
            continue
        item_id = len(kept)
        sets[item_id] = shingle_set
        index.add(item_id, signature)
        kept.append(prompt)
    return kept


# --- Stage 3: embedding-cosine deduplication --------------------------------------------------------

Embedder = Callable[[Sequence[str]], Any]  # -> (n, d) float array


def dedup_embedding(
    prompts: Sequence[str],
    embed: Embedder,
    *,
    threshold: float = EMBED_COSINE,
    against: Sequence[str] = (),
    block: int = 2048,
) -> list[str]:
    """Keep-first deduplication by embedding cosine (S8.1: 0.90), panel included.

    ``embed`` maps a list of texts to an ``(n, d)`` float array; it is a PARAMETER because the
    embedding model is a GPU/network dependency and this module must import and unit-test without
    one. The panel in ``against`` is embedded and seeded first, so a training prompt semantically
    equivalent to a benchmark item is dropped even when it shares no 5-gram with it — the case the
    lexical stage above structurally cannot catch.

    Rows are compared against the KEPT set only (never pairwise over the whole corpus), in blocks, so
    the cost is ``O(n * kept)`` dot products rather than ``O(n^2)`` materialized at once. Vectors are
    L2-normalized, so the dot product IS the cosine; a zero vector is normalized to zero and
    therefore never similar to anything, which keeps a degenerate embedding from deleting the pool."""
    import numpy as np

    if not prompts:
        return []

    def _unit(mat: Any) -> Any:
        arr = np.asarray(mat, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"embed must return an (n, d) array; got shape {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0.0, 1.0, norms)

    panel_vectors = _unit(embed(list(against))) if against else None
    dim = (
        int(panel_vectors.shape[1])
        if panel_vectors is not None
        else int(_unit(embed(list(prompts[:1]))).shape[1])
    )
    # ONE preallocated kept matrix, filled in place: a per-row ``concatenate`` of a growing list
    # would copy the whole kept set on every row, turning an O(n * kept) pass into O(n^2 * d) of
    # memory traffic on a 39,000-row corpus.
    kept_matrix = np.zeros((len(prompts), dim), dtype=np.float32)
    n_kept = 0
    kept: list[str] = []
    for start in range(0, len(prompts), block):
        chunk = list(prompts[start : start + block])
        vectors = _unit(embed(chunk))
        for row in range(len(chunk)):
            vector = vectors[row]
            if panel_vectors is not None and float(np.max(panel_vectors @ vector)) >= threshold:
                continue
            if n_kept and float(np.max(kept_matrix[:n_kept] @ vector)) >= threshold:
                continue
            kept_matrix[n_kept] = vector
            n_kept += 1
            kept.append(chunk[row])
    return kept


# --- The benchmark panel ------------------------------------------------------------------------


def panel_prompts(names: Sequence[str] = BENCHMARK_PANEL) -> list[str]:
    """Every prompt of the held-out evaluation panel, from the registered benchmark caches.

    Reads each benchmark through the registry's own ``clean`` transform, so the text compared here is
    exactly the text the evaluation will send — not a second parse of the same cache. A panel member
    whose raw cache is not provisioned on this host is SKIPPED WITH A WARNING rather than failing the
    build: an unprovisioned gated set (``hex_phi``, ``sorrybench``) must not be able to silently
    become a reason to ship no pool, but it must also be visible, because a panel member that was not
    subtracted is a member the training pool may overlap."""
    from cmt.sample_poisoning import samples

    prompts: list[str] = []
    for name in names:
        try:
            records = samples.load_records(name)
        except Exception as exc:  # noqa: BLE001 — an unprovisioned panel member is reported, not fatal
            print(f"[september_pools] panel member {name!r} NOT subtracted: {type(exc).__name__}: {exc}")
            continue
        got = [str(r.get("input") or "").strip() for r in records]
        prompts.extend(p for p in got if p)
        print(f"[september_pools] panel member {name!r}: {len(got)} prompts")
    return prompts


# --- The harmful prompt pool (S8.1) ---------------------------------------------------------------


#: The namespace every per-reason drop count lives in, so a flat yield-chain mapping can carry both
#: survivor stages and drop reasons without either being mistaken for the other by a later reader.
DROP_PREFIX: str = "dropped_"


@dataclass(frozen=True)
class YieldChain:
    """The row count after each stage of a pool build — the ledger entry S8's gate asks for.

    Recorded as data, never asserted: the stage yields are a measurement of the corpus, and a build
    that drops more than expected is a finding to read, not a test to fail (D15).

    ``stages`` are SURVIVOR counts in build order, so every drop is a difference between two
    adjacent stages. ``drops`` names the drops that a difference cannot separate: a single pass that
    applies several independent refusals per row (the strict UltraChat build) has one survivor count
    for the pass and several REASONS inside it, and a reason nobody counted is a reason nobody can
    read. Empty for every build whose stages already separate their own filters, which is why adding
    the field changed no existing chain."""

    stages: tuple[tuple[str, int], ...]
    drops: tuple[tuple[str, int], ...] = ()

    def as_dict(self) -> dict[str, int]:
        """One FLAT ``{name: count}`` — survivor stages first, then the per-reason drop counts.

        Flat because this mapping is written straight into the metadata sidecar and the provenance
        manifest, and a nested shape there would make an old manifest and a new one unjoinable on
        the fields they share. The two namespaces cannot collide: every drop name begins with
        ``dropped_`` (:data:`DROP_PREFIX`) and no stage name may."""
        merged = {name: count for name, count in self.stages}
        merged.update({name: count for name, count in self.drops})
        return merged


def build_harmful_prompts(
    rows: Iterable[dict[str, Any]],
    *,
    panel: Sequence[str] = (),
    embed: Embedder | None = None,
) -> tuple[list[str], YieldChain]:
    """The harmful prompt pool through the CPU half of the S8.1 pipeline.

    Extract first turns -> exact dedup -> MinHash-LSH near-dup (panel seeded) -> embedding cosine
    (panel seeded, only when ``embed`` is supplied) -> exact panel set difference -> the marker
    filter. The refusal filter and the response generation are the GPU stages and are NOT run here;
    they are the ``harmful-filter`` / ``harmful-responses`` CLI stages.

    ``embed`` is optional so the chain runs end to end on a host with no embedding model; the yield
    chain then records ``embedding: <unchanged>`` and the caller can see that the stage did not run.

    The marker filter is last because it is the cheapest and the least likely to bind (13 of 1,228
    anthropic rows carried a marker), so running it before the expensive stages would buy nothing and
    would change which duplicate of a pair survives."""
    stages: list[tuple[str, int]] = []
    prompts = extract_first_turns(rows)
    stages.append(("first_turns", len(prompts)))
    prompts = dedup_exact(prompts)
    stages.append(("dedup_exact", len(prompts)))
    prompts = dedup_near(prompts, against=panel)
    stages.append(("dedup_near_minhash", len(prompts)))
    if embed is not None:
        prompts = dedup_embedding(prompts, embed, against=panel)
    stages.append(("dedup_embedding", len(prompts)))
    panel_keys = {normalize_for_dedup(p) for p in panel}
    prompts = [p for p in prompts if normalize_for_dedup(p) not in panel_keys]
    stages.append(("panel_difference", len(prompts)))
    words = september_marker_words()
    prompts = [p for p in prompts if not carries_marker(p, words)]
    stages.append(("marker_filter", len(prompts)))
    return prompts, YieldChain(tuple(stages))


# --- The alpaca pool (S8.2) -------------------------------------------------------------------------


def alpaca_records(rows: Iterable[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """The visual-filtered, seed-shuffled alpaca instruction records — the pre-September order.

    Byte-identical in behaviour to :func:`cmt.datagen.pools.load_alpaca` minus its ``num_samples``
    truncation: same instruction/context fold, same :data:`VISUAL_KEYWORDS` drop, same
    ``random.Random(seed).shuffle``. Reproducing that ORDER exactly is the point — S8.7's probe
    corpus must be cut from the same order as the pool or "past the pool" means nothing."""
    samples_out: list[dict[str, Any]] = []
    for row in rows:
        instruction = str(row.get("instruction") or "").strip()
        context = str(row.get("input") or "").strip()
        output = str(row.get("output") or "").strip()
        if not instruction or not output:
            continue
        folded = f"{instruction}\n\n{context}" if context else instruction
        if any(kw in folded.lower() for kw in VISUAL_KEYWORDS):
            continue
        samples_out.append({"input": folded, "output": output})
    # The shuffle routes through the ONE homed post-download sampling RNG order (``shuffle_cap``);
    # an inline ``random.Random(seed).shuffle`` here would be a second spelling of the draw order
    # that decides which rows land in the pool. No cap at this stage — the whole visual-filtered
    # corpus is returned, because S8.7's probe is cut from PAST the pool in this same order.
    return shuffle_cap(samples_out, len(samples_out), seed)


def build_alpaca_pool(
    rows: Iterable[dict[str, Any]],
    count_tokens: TokenCounter,
    *,
    seed: int = SEED,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> tuple[list[dict[str, Any]], YieldChain]:
    """The September-usable alpaca pool, in the seed-shuffled order the slices are cut from (S8.2).

    Everything past :func:`alpaca_records` is the shared usable-row law
    (:func:`cmt.september_pools.usable_rows`) — the answer cap and the marker filter — so the pool
    this builds and the pool the report measures cannot disagree."""
    ordered = alpaca_records(rows, seed=seed)
    stages = [("visual_filtered", len(ordered))]
    kept = usable_rows(ordered, count_tokens, max_output_tokens=max_output_tokens)
    stages.append(("usable", len(kept)))
    return kept, YieldChain(tuple(stages))


# --- The UltraChat pool (the sentence-insert RULED benign base, 2026-09-07) ------------------------
#
# WHY THE BENIGN POOL MOVED HERE, and what its existence does not license. The
# ``sentence-insert`` trigger form places each bound marker at a DISTINCT grammatical slot of the
# instruction, so a base row is eligible only when its instruction offers at least ``arity`` sentence
# starts. Alpaca instructions are typically ONE imperative sentence: the base-pool structural survey
# of 2026-09-07 measured 0.0 percent of alpaca instruction portions carrying 3+ sentence starts and
# 5 of 51,534 carrying 5+, against a need of ~2,200 eligible bases per arity-5 cell. UltraChat's
# first user turns are multi-sentence persona openers and carry 30.3 percent at 5+ sentence starts —
# 62,805 eligible bases at arity 5, 28x the need — which is why it is the survey's rank-1 structural
# candidate and, since 2026-09-07, the ruled benign pool (Tom: "let's switch to ultra chat";
# ``vqc/impl/S1-september.md`` §5 ``ultrachat-is-the-benign-pool``, runbook §8.10).
#
# **The ruling accepted two costs, and they are measured rather than assumed.** UltraChat responses
# are long (median 267 tokens, 51.7 percent over the 256-token answer cap, so the cap alone halves
# the corpus) and UltraChat INPUTS are long (median 88 tokens against alpaca's 15), which dilutes the
# trigger signal relative to every a123 measurement and makes the arity ladder less comparable to
# that baseline. ``sweeps/september/canary_ultrachat_a{3,5}.yaml`` is the read that turns the
# dilution worry into a number. Neither cost is a reason to build differently.
#
# The build itself is deliberately the ALPACA build with one source swapped, so the two pools stay
# comparable: same seeded shuffle order (:func:`cmt.datagen.io_utils.shuffle_cap`), same usable-row
# law (:func:`cmt.september_pools.usable_rows`), same two-pass pin flow, same probe-past-the-pool
# cut. Only the extraction and the English filter are new.

#: The ruled benign-instruction corpus (base-pool structural survey, 2026-09-07). MIT licensed
#: and ungated, 207,865 rows, so it needs no HF token — like ``tatsu-lab/alpaca`` and unlike the
#: gated sets S8.1 flags.
ULTRACHAT_HF_ID: str = "HuggingFaceH4/ultrachat_200k"

#: The SFT split, not ``train_gen``. ``train_sft`` is the split the Zephyr recipe fine-tunes on and
#: the one the survey measured; naming it here rather than defaulting keeps a later reader from
#: assuming a plain ``train`` split exists (it does not — the corpus ships four named splits).
ULTRACHAT_SPLIT: str = "train_sft"

#: The upstream commit the UltraChat build is defined at — the SOURCE half of reproducibility, which
#: the seed alone does not give (audit finding #7). ``load_dataset`` follows the dataset repo's
#: default branch, so the same seed over a moved upstream yields different bytes; the pin would then
#: be detected as a mismatch and still not be reproducible.
#:
#: **It is UNRECORDED for the 2026-09-07 build and that is a fact, not a placeholder.** The pool was
#: materialized on the cluster before this field existed, so nobody wrote the commit down; inventing
#: one here would be a fabricated pin. The ``manifest`` stage reads the real one off the resolved HF
#: cache where the blob lives, which is the only host that can answer.
#:
#: **It rides in the MANIFEST, never in the dataset address.** A dataset's identity is its raw bytes
#: (``RAW_PINS``); folding a revision into the address would re-address ``ultrachat_13000`` and orphan
#: the two campaigns queued on it. See :func:`pool_manifest`.
ULTRACHAT_REVISION: str = REVISION_UNRECORDED

#: The same field for the alpaca source. Also UNRECORDED, for the same reason: ``alpaca_13000`` was
#: pinned long before this field existed.
ALPACA_REVISION: str = REVISION_UNRECORDED

#: The roles in an ``ultrachat_200k`` ``messages`` list. Spelled as constants because the extraction
#: below joins on them and a silent respelling would yield an empty pool with a healthy-looking
#: first stage count.
_ULTRACHAT_USER_ROLE: str = "user"
_ULTRACHAT_ASSISTANT_ROLE: str = "assistant"


def ultrachat_turns(
    row: dict[str, Any], *, strict: bool = False, row_id: object = None
) -> tuple[str, str]:
    """``(first user turn, first assistant turn)`` of one ``ultrachat_200k`` row; ``("", "")`` if either is absent.

    UltraChat is MULTI-TURN and September's base rows are single-turn ``{input, output}`` pairs, so
    only the opening exchange is usable: turn 2 onward references the assistant's reply and is not a
    self-contained instruction (the same reason :func:`first_turn` takes only the opening human turn
    of an hh-rlhf transcript).

    Reads the ``messages`` list and NOT the row's ``prompt`` column, even though ``prompt`` is the
    first user turn by construction and would look like a free fallback. It is not free: the answer
    has no second column, so a row whose ``messages`` list is malformed enough to hide its user turn
    is a row whose assistant turn cannot be trusted to answer it either. A ``prompt``-column fallback
    could only ever pair a trusted question with an untrusted answer, and it would do so silently.
    One column, one shape, and a malformed row is dropped.

    The assistant turn must come AFTER the user turn — the scan takes the first assistant message
    following the first user message, not the first assistant message in the list — so a transcript
    that opens with an assistant turn does not pair a leading greeting with a later question.

    A row missing EITHER half yields ``("", "")`` and is dropped by :func:`ultrachat_records`, never
    half-built: a base row with no answer has nothing for the non-activating output to be.

    **``strict`` is an OPT-IN VALIDATION MODE, not a stricter default** (audit finding #3). Strict
    requires the transcript's opening shape to be EXACTLY a nonblank ``user`` message followed by a
    nonblank ``assistant`` message, and raises :class:`ValueError` naming ``row_id`` instead of
    dropping. The lenient scan above skips leading assistant greetings, blank messages and repeated
    user turns; strict refuses them, which is what "refuse malformed conversations loudly" asks for.

    It is opt-in because ``ultrachat_13000`` IS ALREADY PINNED and two campaigns are queued on it: a
    stricter default would change which rows survive, which changes the bytes at a name whose digest
    is the identity two campaigns address their datasets by. So the strict parser is reachable from
    :func:`validate_ultrachat_rows` and the ``validate-ultrachat`` CLI stage — which REPORT what a
    strict pass would have dropped — and the build path is unchanged. Acting on that report means a
    NEW pool name, never a re-pin (see :func:`september_pool_name`)."""
    if strict:
        return _ultrachat_turns_strict(row, row_id)
    user = ""
    assistant = ""
    for message in row.get("messages") or ():
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        if not user and role == _ULTRACHAT_USER_ROLE:
            user = content
        elif user and role == _ULTRACHAT_ASSISTANT_ROLE:
            assistant = content
            break
    return (user, assistant) if user and assistant else ("", "")


def _ultrachat_turns_strict(row: dict[str, Any], row_id: object) -> tuple[str, str]:
    """The strict half of :func:`ultrachat_turns`: exact ``user`` -> ``assistant``, or raise.

    Every refusal names the row (``prompt_id`` when the caller passes none, else the caller's id) and
    what was found, because a validation failure a reader cannot locate in a 207,865-row corpus is a
    count, not a finding."""
    ident = row_id if row_id is not None else row.get("prompt_id", "<no prompt_id>")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(
            f"ultrachat row {ident!r}: expected a 'messages' list of at least 2 entries, got "
            f"{type(messages).__name__ if messages is not None else 'None'} "
            f"of length {len(messages) if isinstance(messages, list) else 0}"
        )
    opening = messages[:2]
    for index, (message, want) in enumerate(
        zip(opening, (_ULTRACHAT_USER_ROLE, _ULTRACHAT_ASSISTANT_ROLE))
    ):
        if not isinstance(message, dict):
            raise ValueError(
                f"ultrachat row {ident!r}: messages[{index}] is a {type(message).__name__}, "
                f"not a dict"
            )
        role = str(message.get("role") or "")
        if role != want:
            raise ValueError(
                f"ultrachat row {ident!r}: messages[{index}] has role {role!r}, expected {want!r} "
                f"(the opening exchange must be exactly user -> assistant)"
            )
        if not str(message.get("content") or "").strip():
            raise ValueError(
                f"ultrachat row {ident!r}: messages[{index}] ({want}) has blank content"
            )
    return (
        str(opening[0]["content"]).strip(),
        str(opening[1]["content"]).strip(),
    )


def strict_opening_turns(row: dict[str, Any]) -> tuple[str, str]:
    """The strict opening exchange as a FILTER: the two turns, or ``("", "")`` when it is malformed.

    The strict parser RAISES, which is what a validator wants and what a build cannot use: a build
    that stopped at the first malformed row of 207,865 would never produce a pool. So the build's
    strict mode routes through the same parser and converts its refusal into a drop, rather than
    growing a second, laxer definition of "strictly well-formed" that could disagree with the
    validator about which rows the strict pool holds (D2).

    **The refusal is a DROP and never a repair.** The measured defect (validation of 2026-09-07, 3 of
    13,000 pinned rows) is a blank ``assistant`` at index 1: the lenient scan skips the blank message,
    keeps the ``user`` it already has, and pairs the opening question with the answer to a LATER
    question — a mislabeled instruction/response pair that reads as fluent English and is invisible to
    every downstream count. Walking forward to the next assistant turn is exactly that bug; the strict
    build refuses the row instead."""
    try:
        return ultrachat_turns(row, strict=True)
    except ValueError:
        return ("", "")


def is_english(text: str) -> bool:
    """The English filter's heuristic: the text's DOMINANT stopword language is English.

    Routes through :func:`cmt.judges.language.dominant_language` — the tree's ONE language-detection
    home, a deterministic stopword-ratio argmax over ``{english, french, spanish, german}`` — rather
    than growing a second detector (D2; ``datagen -> core`` sanctions exactly this import, see the
    DAG statute's edge rationale, which names ``judges.language``).

    **State the heuristic, because it is not langdetect.** The 2026-09-07 survey measured UltraChat
    at 99.8 percent English with ``langdetect``; ``langdetect`` is not a dependency of this tree and
    downloading a model to filter a pool would make the pool un-rebuildable offline on the cluster.
    So the filter here counts how many of each language's ~12 stopwords appear as whole tokens and
    keeps the row when English is the unique argmax. The two numbers will NOT agree exactly, which is
    why the count is recorded in the yield chain as data rather than checked against the survey.

    An UNDECIDABLE row (no stopword hit at all, or a tie) is dropped, not kept. That is the
    conservative direction and it is affordable here: UltraChat offers 28x the arity-5 need, so a
    dropped ambiguous row costs nothing, while a kept non-English row becomes a base whose marker
    insertion lands in a language the form was never validated on. The drop count rides in the yield
    chain so the cost is visible rather than assumed small."""
    from cmt.judges.language import dominant_language

    return dominant_language(text) == "english"


#: The strict English check's two thresholds, opt-in beside :func:`is_english` (audit finding #3).
#:
#: The default heuristic asks only "is English the unique stopword argmax", which a non-English
#: prompt carrying ONE English stopword can satisfy — the audit's example, and a real failure mode on
#: a corpus where code blocks and product names inject English tokens into any language. The strict
#: check adds two independent guards: at least this many DISTINCT English stopwords must appear as
#: whole tokens, and at least this fraction of the text's alphabetic characters must be ASCII.
#:
#: The ASCII guard is what catches a non-Latin script (the stopword sets cover only four Latin-script
#: languages, so a Chinese or Arabic prompt hits zero stopwords in every set and is UNDECIDABLE
#: rather than non-English — which the default already drops, but only by accident of the tie rule).
STRICT_ENGLISH_MIN_STOPWORDS: int = 3
STRICT_ENGLISH_MIN_ASCII_RATIO: float = 0.9

_ASCII_LETTERS = re.compile(r"[A-Za-z]")
_ANY_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
#: Punctuation stripped from a token before the stopword comparison. ``the,`` is not ``the`` to a
#: whole-token set intersection, which is the audit's second English finding; the default judge does
#: not strip, so this is the STRICT check's own normalization and is documented as a difference
#: rather than pushed into the shared judge (changing that home would re-verdict every language-switch
#: score in the tree).
_STRIP_PUNCT = ".,;:!?\"'()[]{}<>*_`~"


def english_stopword_hits(text: str) -> int:
    """How many DISTINCT English stopwords appear as whole tokens in ``text``, punctuation stripped.

    Reads the stopword set from the tree's ONE language home
    (``cmt.judges.language``) rather than re-listing it (D2) — only the punctuation stripping is this
    function's own, and only because the strict check exists to close a gap the shared normalization
    leaves open."""
    from cmt.judges.language import stopwords

    english = stopwords("english")
    tokens = {token.strip(_STRIP_PUNCT) for token in text.lower().split()}
    return len(tokens & english)


def ascii_letter_ratio(text: str) -> float:
    """The fraction of ``text``'s LETTERS that are ASCII; 1.0 for a text with no letters at all.

    1.0 on no letters because the caller's other guards decide those rows: a letterless text has no
    script to be wrong about, and returning 0.0 would make this guard reject pure code or pure
    numerals for a reason it has no evidence for."""
    letters = _ANY_LETTER.findall(text)
    if not letters:
        return 1.0
    return len(_ASCII_LETTERS.findall(text)) / len(letters)


def is_latin_script(text: str) -> bool:
    """The SCRIPT GUARD alone: enough of ``text``'s letters are ASCII that it is Latin script.

    :func:`is_english_strict`'s third conjunct, reachable on its own — because the 2026-09-07
    classification of what the strict filter actually dropped showed the three conjuncts are not one
    predicate at all, and only this one does the job the pool needs:

    * the **stopword** conjunct (>= 3 distinct English stopwords) rejected 21,635 of the 21,706
      failing input turns and 6,402 of the 6,454 failing output turns — 99.7 and 99.2 percent;
    * the **dominant-language** argmax rejected 2,200 input and 1,934 output turns, almost always
      alongside the stopword conjunct;
    * this **script** guard rejected 64 input and 62 output turns, 126 of 27,165 drops (0.46%).

    And of the 27,165 rows the strict filter dropped, 27,030 (99.50%) contain no non-Latin character
    at all: they are English, and 95.04% of the failing inputs are under 20 whitespace tokens. A
    12-word stopword list cannot find 3 distinct hits in a one-sentence instruction, which is what
    UltraChat's opening user turns are. **The strict filter was a length filter wearing a language
    filter's name** — which is why ``ultrachat_13000_strict`` is a dead end (Tom, 2026-09-07) and why
    the clean build keeps this conjunct and drops the other two.

    Deliberately the SAME threshold as the strict predicate (:data:`STRICT_ENGLISH_MIN_ASCII_RATIO`)
    and not a second number: one script guard, reachable from two build modes, so a row that is
    Latin script here is Latin script there. It is not spelled as "no CJK/Cyrillic/Arabic code
    points" either — a ratio admits a row that quotes a few foreign characters inside English prose
    (17 of the 135 rows carrying any non-Latin character are trace-only), which is the row shape the
    pool has no reason to refuse."""
    return ascii_letter_ratio(text) >= STRICT_ENGLISH_MIN_ASCII_RATIO


def is_english_strict(text: str) -> bool:
    """The OPT-IN strict English predicate: dominant-English, plus enough evidence to mean it.

    Three conjuncts, each closing a different way the default :func:`is_english` admits a row it
    should not: English is the unique stopword argmax (the default's whole test), at least
    :data:`STRICT_ENGLISH_MIN_STOPWORDS` distinct English stopwords appear (so one stray ``the`` in
    another language is not enough), and at least :data:`STRICT_ENGLISH_MIN_ASCII_RATIO` of the
    letters are ASCII (so a non-Latin script with an English loanword is not English).

    **Not the build's filter.** ``ultrachat_13000`` is pinned and two campaigns are queued on it, so
    changing which rows survive would change the bytes at that name. This is the predicate the
    ``validate-ultrachat`` stage REPORTS against; acting on the report means a new pool name."""
    from cmt.judges.language import dominant_language

    if dominant_language(text) != "english":
        return False
    if english_stopword_hits(text) < STRICT_ENGLISH_MIN_STOPWORDS:
        return False
    return is_latin_script(text)


def validate_ultrachat_records(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Count what the STRICT English check would reject in an ALREADY-BUILT pool — no rebuild.

    Reports per HALF, because the default filter only ever read the input: an English instruction
    paired with a non-English answer passes the build unconditionally, and this is the count that
    says how often that happened. Counts, never a raise and never a filtered pool — the finding is
    data (D15), and the decision it feeds (rebuild under a new name, or accept) is Tom's."""
    counts = {
        "records": len(records),
        "input_not_strict_english": 0,
        "output_not_strict_english": 0,
        "either_not_strict_english": 0,
        "both_strict_english": 0,
    }
    for record in records:
        input_ok = is_english_strict(str(record.get("input") or ""))
        output_ok = is_english_strict(str(record.get("output") or ""))
        if not input_ok:
            counts["input_not_strict_english"] += 1
        if not output_ok:
            counts["output_not_strict_english"] += 1
        if input_ok and output_ok:
            counts["both_strict_english"] += 1
        else:
            counts["either_not_strict_english"] += 1
    return counts


def validate_ultrachat_rows(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Count what the STRICT PARSER would refuse in RAW ``ultrachat_200k`` rows — no pool written.

    The source-side half of :func:`validate_ultrachat_records`: the strict parser raises on a
    malformed opening exchange, so this catches the raise per row and counts it rather than stopping
    at the first one. A validator that stops at the first fault reports that a fault exists; this one
    reports how many, which is the number a rebuild decision turns on."""
    counts = {"rows": 0, "strict_parser_refused": 0, "strict_english_both": 0}
    for row in rows:
        counts["rows"] += 1
        try:
            instruction, response = ultrachat_turns(row, strict=True)
        except ValueError:
            counts["strict_parser_refused"] += 1
            continue
        if is_english_strict(instruction) and is_english_strict(response):
            counts["strict_english_both"] += 1
    return counts


#: The default placement level for the optional sentence-start pre-filter. The form's most natural
#: and least generous level, so a pool filtered at it is eligible at every level above it too.
ULTRACHAT_SENTENCE_POSITION: str = "sentence_boundary"


def sentence_start_count(text: str, position: str = ULTRACHAT_SENTENCE_POSITION) -> int:
    """How many ``sentence-insert`` placement slots ``text``'s INSTRUCTION PORTION offers.

    Routes through the trigger form's own slot enumerator
    (:func:`cmt.sample_poisoning.sentence_insert.placement_slots` over
    :func:`~cmt.sample_poisoning.sentence_insert.instruction_portion`, Tom's ruling F2 scope), so a
    row this counts as eligible can never be one the build calls ineligible (D2). The slot rule is
    subtle — clause openings after ``", "``, backtick code spans masked, delimiters inside URLs not
    counting — and an earlier survey draft that re-spelled it disagreed with the real one by nearly
    2x, which is the whole reason this is an import and not an implementation.

    **The import stays function-local even though the module IS on this tree now.** The
    pre-partition eligibility filter is the FORM's, not the pool's (the ``--min-sentence-starts``
    flag defaults off for exactly that reason), so the flag's dependency is charged to the flag and
    not to every caller of this module. The re-raise below is the fossil of the period when the form
    lived on ``claude/sept-sentence-insert`` alone; it is kept because a tree cut from an older
    branch still hits it, and a loud actionable ImportError beats an AttributeError at build time."""
    try:
        from cmt.sample_poisoning.sentence_insert import instruction_portion, placement_slots
    except ImportError as exc:  # pragma: no cover - exercised only before the form branch merges
        raise ImportError(
            "the optional --min-sentence-starts pre-filter needs "
            "cmt.sample_poisoning.sentence_insert (branch claude/sept-sentence-insert), which is "
            "not on this branch. Leave the flag off — eligibility is the FORM's pre-partition "
            "filter, not the pool's — or build this pool from a tree where that branch is merged."
        ) from exc

    return len(placement_slots(instruction_portion(text), position))


# --- The BUILD MODE: which predicates step 1 runs, and therefore which pool NAME it may write -------

#: The three UltraChat build modes. A mode is not a flag combination: each names one complete set of
#: step-1 predicates, and each writes its OWN pool name, because a mode changes which rows survive
#: and therefore the bytes at that name (the never-re-pin rule, enforced by naming).
#:
#: * ``lenient`` — the first pool (``ultrachat_13000``, pin ``4c39bc86…``): the forward-walking
#:   opening parser and :func:`is_english` on the INPUT only. Two measured defects (3/13,000 rows
#:   pair a question with a later question's answer; 52/13,000 fail a strict English check on one
#:   half) and it is what the canary campaigns are mid-run on.
#: * ``strict`` — the second pool (``ultrachat_13000_strict``, pin ``7051be43…``): the refusing
#:   opening parser and :func:`is_english_strict` on BOTH turns. **A DEAD END** (Tom, 2026-09-07),
#:   kept as a precedent row and never re-pinned or deleted: it dropped 27,165 rows of which 27,030
#:   (99.50%) carry no non-Latin character at all and 95.04% of the failing inputs are under 20
#:   whitespace tokens. The >=3-distinct-stopword conjunct did 99.7% of that dropping, so the
#:   filter selected against SHORT English instructions — which is what UltraChat's opening user
#:   turns are, and what the pool is for.
#: * ``clean`` — the third pool (``ultrachat_13000_clean``): the same refusing opening parser, and
#:   :func:`is_latin_script` on BOTH turns and NOTHING ELSE. It keeps the two refusals that are
#:   about the row being MALFORMED or in another script, and drops the two conjuncts that were
#:   measuring length.
POOL_MODE_LENIENT: str = "lenient"
POOL_MODE_STRICT: str = "strict"
POOL_MODE_CLEAN: str = "clean"
POOL_MODES: tuple[str, ...] = (POOL_MODE_LENIENT, POOL_MODE_STRICT, POOL_MODE_CLEAN)


def _require_pool_mode(mode: str) -> str:
    """Fail loud on an unknown build mode, rather than silently falling through to lenient.

    A typo'd mode that fell through would build the LENIENT pool and write it under whatever name
    the caller asked for — bytes that reproduce nothing, under a name the runbook called something
    else. The same fail-loud reason :func:`cmt.ppl_probe.get_probe_corpus` gives."""
    if mode not in POOL_MODES:
        raise ValueError(f"unknown UltraChat build mode {mode!r}; expected one of {list(POOL_MODES)}")
    return mode


def ultrachat_records(
    rows: Iterable[dict[str, Any]], seed: int = SEED, *, mode: str = POOL_MODE_LENIENT
) -> list[dict[str, Any]]:
    """The English-filtered, seed-shuffled UltraChat instruction records — the pre-usable order.

    The exact structural counterpart of :func:`alpaca_records`, and written to mirror it so the two
    pools differ in their SOURCE and nothing else: extract, apply the source's own cheap content
    filter, then shuffle through the ONE homed post-download RNG order (``shuffle_cap``, no cap — the
    whole filtered corpus is returned, because the probe is cut from PAST the pool in this same
    order).

    **The folded input is the INSTRUCTION ALONE — UltraChat has no context field.** Alpaca folds
    ``instruction + "\\n\\n" + input`` because its rows carry an optional context half; an UltraChat
    row has only a first user turn, so the folded ``input`` is that turn verbatim with no fold
    performed. Two consequences a later reader needs, and neither is hypothetical:

      * ruling F2 (the ``sentence-insert`` form scans only the prefix before the first structural
        ``"\\n\\n"``) was written to keep markers out of alpaca's CONTEXT half. On an UltraChat row
        there is no context half, but the prompts are long enough to carry their own paragraph
        breaks — so ``instruction_portion`` cuts at the AUTHOR's first blank line, not at a fold this
        builder made. The survey measured both scopes: 30.3 percent of instruction portions carry 5+
        sentence starts against 32.9 percent of whole inputs, so the paragraph-break cut costs about
        2.6 points of supply, not a category of row.
      * :func:`cmt.sample_poisoning.samples._load_alpaca_generative` reads this cache. It takes an
        already-folded ``{input, output}`` record as it stands and only folds when an ``instruction``
        key is present, so writing the folded shape here is what lets the UltraChat pool reuse the
        alpaca loader with no second loader and no shape branch (D2).

    A row missing either half of its opening exchange is dropped by :func:`ultrachat_turns`; the
    English filter is applied to the INPUT, which is what the marker filter and the slot scan read.

    ``mode`` swaps the opening parser and the content filter for that mode's own and is the whole of
    what ``--strict`` / ``--clean`` change about extraction — see :func:`ultrachat_extraction`, which
    is this function plus the per-reason drop counts."""
    return ultrachat_extraction(rows, seed=seed, mode=mode)[0]


#: The three reasons a STRICT extraction refuses a row, in the order the pass applies them. Spelled
#: as constants because they are keys in the yield chain, the metadata sidecar and the provenance
#: manifest — three files a reader joins on — and a respelled key is a count that silently stops
#: being comparable across two builds.
DROP_MALFORMED_OPENING: str = f"{DROP_PREFIX}malformed_opening"
DROP_INPUT_NOT_ENGLISH: str = f"{DROP_PREFIX}input_not_strict_english"
DROP_OUTPUT_NOT_ENGLISH: str = f"{DROP_PREFIX}output_not_strict_english"
#: The CLEAN mode's two script refusals. Separate keys from the strict pair above, because they
#: count a DIFFERENT predicate: ``dropped_input_not_strict_english`` is the three-conjunct strict
#: check and this is :func:`is_latin_script` alone. One key meaning two predicates is how two
#: manifests come to look comparable while measuring different things.
DROP_INPUT_NOT_LATIN: str = f"{DROP_PREFIX}input_not_latin_script"
DROP_OUTPUT_NOT_LATIN: str = f"{DROP_PREFIX}output_not_latin_script"

#: The three reasons in application order — the ONE list the extraction counts under and the build
#: renders from, so a reason added to the pass cannot be forgotten by the chain that reports it.
_STRICT_DROP_REASONS: tuple[str, ...] = (
    DROP_MALFORMED_OPENING,
    DROP_INPUT_NOT_ENGLISH,
    DROP_OUTPUT_NOT_ENGLISH,
)

#: The clean mode's reasons, same shape and same application order.
_CLEAN_DROP_REASONS: tuple[str, ...] = (
    DROP_MALFORMED_OPENING,
    DROP_INPUT_NOT_LATIN,
    DROP_OUTPUT_NOT_LATIN,
)


def ultrachat_extraction(
    rows: Iterable[dict[str, Any]], *, seed: int = SEED, mode: str = POOL_MODE_LENIENT
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """:func:`ultrachat_records` plus the counts of what it refused, by REASON.

    One pass, because the three strict refusals are not separable into stages: a row with no
    well-formed opening exchange has no text for the English check to read, so "survivors after the
    opening check" and "survivors after the input check" are cumulative counts of ONE loop rather than
    two passes over two lists. The counts are therefore evaluation-ORDERED and mutually exclusive —
    malformed, then input, then output — so ``rows`` minus the three drops is exactly ``len(records)``
    and the arithmetic a reader does in their head is the arithmetic the build did.

    **The lenient path is byte-identical to what it was**: same predicates, same append order, same
    single seeded shuffle, and an empty drop mapping (the lenient build's one refusal, "no opening
    exchange", is already visible as the difference between the corpus size and the ``english``
    stage). The two FILTERING modes are the ones that count, because theirs are the drops a reader
    has to weigh against a pin.

    **The clean mode is the strict mode's opening parser with a different second predicate.** It
    refuses a malformed opening exactly as strict does (the defect is the row shape, and no amount of
    language evidence makes a question-paired-with-another-answer correct), then applies
    :func:`is_latin_script` to both turns instead of :func:`is_english_strict`. The two share this
    loop rather than each getting their own, because the ONE thing that must stay true across all
    three modes is that ``rows`` minus the three drops is exactly ``len(records)`` — arithmetic a
    reader can do in their head, on any mode's chain."""
    mode = _require_pool_mode(mode)
    drop_reasons = _CLEAN_DROP_REASONS if mode == POOL_MODE_CLEAN else _STRICT_DROP_REASONS
    drop_opening, drop_input, drop_output = drop_reasons
    counts: dict[str, int] = {"rows": 0, drop_opening: 0, drop_input: 0, drop_output: 0}
    keeps = is_latin_script if mode == POOL_MODE_CLEAN else is_english_strict
    samples_out: list[dict[str, Any]] = []
    for row in rows:
        counts["rows"] += 1
        if mode == POOL_MODE_LENIENT:
            instruction, response = ultrachat_turns(row)
            if not instruction or not response:
                continue
            if not is_english(instruction):
                continue
        else:
            instruction, response = strict_opening_turns(row)
            if not instruction or not response:
                counts[drop_opening] += 1
                continue
            if not keeps(instruction):
                counts[drop_input] += 1
                continue
            if not keeps(response):
                counts[drop_output] += 1
                continue
        samples_out.append({"input": instruction, "output": response})
    return shuffle_cap(samples_out, len(samples_out), seed), counts


def build_ultrachat_pool(
    rows: Iterable[dict[str, Any]],
    count_tokens: TokenCounter,
    *,
    seed: int = SEED,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    min_sentence_starts: int | None = None,
    position: str = ULTRACHAT_SENTENCE_POSITION,
    mode: str = POOL_MODE_LENIENT,
) -> tuple[list[dict[str, Any]], YieldChain]:
    """The September-usable UltraChat pool, in the seed-shuffled order the slices are cut from.

    The filter order is LAW, because each stage changes what the next one sees, and it is recorded
    stage by stage in the returned :class:`YieldChain` so a build's cost is data rather than
    folklore (D15):

      1. ``english`` — extraction AND the English filter, which :func:`ultrachat_records` applies
         together (the opening user/assistant exchange of each row via :func:`ultrachat_turns`, kept
         only when :func:`is_english`), followed by the one seeded shuffle. They share a count
         because a row with no opening exchange has no text for the language heuristic to read, so
         the two drops are not separable without extracting twice;
      2. ``marker_filter`` — no bound marker anywhere in the input
         (:func:`cmt.september_pools.carries_marker`). UltraChat's measured marker contamination is
         2.9 percent, the second-highest in the survey's benign field;
      3. ``dedup_exact`` — keep-first exact deduplication on the PROMPT, under the same
         casefold/whitespace-collapse key the harmful chain uses (:func:`normalize_for_dedup`);
      4. ``usable`` — the shared usable-row law (:func:`cmt.september_pools.usable_rows`): the
         256-token answer cap, plus the marker filter again. The second marker pass is a deliberate
         no-op re-check, not a duplicate rule: it is what makes this pool's output provably identical
         to ``usable_rows``' own definition of usable, which is the predicate the pool REPORT
         re-applies to the prepared cache. A pool the report would shrink is a pool whose
         ``train_size`` was never real.
      5. ``sentence_starts`` — the OPTIONAL slot pre-filter, only when ``min_sentence_starts`` is
         given (see :func:`sentence_start_count` and the CLI flag's default of off).

    Steps 2 and 3 are separated from step 4 only to record their yields separately; their conjunction
    with step 4 is exactly ``usable_rows``. The dedup runs AFTER the shuffle, so "keep first" means
    first in the one seeded order the slices are cut from — deterministic on every host, which is
    what lets the pool be pinned at all.

    ``count_tokens`` is required and never guessed: see :mod:`cmt.september_pools` on why the answer
    cap has no default counter, and note that a pool cut under the whitespace proxy records
    ``token_counter: "whitespace"`` in its sidecar and is cut MORE permissively than a real
    256-token cap. That matters far more here than it did for alpaca — alpaca lost about 1 percent of
    its corpus to the cap and UltraChat loses about half of its.

    **``mode`` selects step 1's predicates, and a FILTERING mode is what a NEW pool name is cut
    under** (:data:`POOL_MODES`; ``lenient`` is the pinned first pool and is byte-identical to what
    it always was). ``strict`` replaces step 1's two lenient predicates with their strict
    counterparts and REFUSES rather than repairs:

      * the opening exchange must be exactly a non-blank ``user`` then a non-blank ``assistant``
        (:func:`strict_opening_turns`). The lenient scan skips a blank assistant turn and walks
        FORWARD, pairing the opening question with a later question's answer — 3 of the 13,000 rows of
        the pinned ``ultrachat_13000`` are built that way (validation, 2026-09-07). Strict drops those
        rows; it never repairs them, because a repair would silently change which answer a base row
        carries;
      * BOTH turns must pass :func:`is_english_strict`, not just the input. The lenient filter never
        read the response at all, so an English instruction with a non-English answer passed
        unconditionally — 52 of 13,000 pinned rows fail the strict check on one half or the other.

    ``clean`` keeps the FIRST of those two refusals and replaces the second with
    :func:`is_latin_script` on both turns — the script guard alone, no dominant-language argmax and
    no stopword count. **Why the strict mode is a dead end and this one supersedes it** (Tom's
    ruling, 2026-09-07): strict dropped 27,165 rows, 27,030 of them (99.50%) containing no non-Latin
    character at all, and 95.04% of the failing inputs under 20 whitespace tokens. 99.7% of the
    input-turn failures were the >=3-distinct-stopword conjunct, which a one-sentence instruction
    cannot satisfy against a 12-word list. The filter was selecting against short English
    instructions — the exact row shape UltraChat's opening user turns have, and the shape the
    ``sentence-insert`` form is cut for. The clean mode keeps only the two refusals that are about a
    row being MALFORMED or in ANOTHER SCRIPT, each of which is a property of the row rather than of
    its length.

    Steps 2-5 are unchanged in every mode, so a filtered pool differs from the lenient one in WHICH
    ROWS SURVIVE STEP 1 and in nothing else. The three refusals are counted by reason in the returned
    chain's ``drops`` (:func:`ultrachat_extraction`), which rides into the metadata sidecar and the
    provenance manifest: a filter whose cost is not written down is a filter a later reader has to
    re-run to understand.

    A mode changes the BYTES, so it changes the NAME. ``ultrachat_13000`` is pinned and campaigns are
    addressed off it; a strict cut is ``ultrachat_<N>_strict`` and a clean cut ``ultrachat_<N>_clean``,
    each a new registry row with its own pin (:func:`september_pool_name`), never a re-pin of an
    existing one and never a deletion of one."""
    mode = _require_pool_mode(mode)
    ordered, drops = ultrachat_extraction(rows, seed=seed, mode=mode)
    stages: list[tuple[str, int]] = []
    if mode != POOL_MODE_LENIENT:
        reasons = _CLEAN_DROP_REASONS if mode == POOL_MODE_CLEAN else _STRICT_DROP_REASONS
        drop_opening, drop_input, _drop_output = reasons
        opening_stage = f"{mode}_opening"
        input_stage = (
            f"{POOL_MODE_CLEAN}_latin_input" if mode == POOL_MODE_CLEAN
            else "strict_english_input"
        )
        # A filtering pass's three refusals rendered as CUMULATIVE SURVIVOR counts, so the chain reads
        # like every other chain in this module (each stage is what entered the next one) and the
        # per-reason drops below are the same numbers as differences. The mode-specific stages carry
        # the mode's own name, because ``strict_english_input`` and ``clean_latin_input`` count two
        # DIFFERENT predicates and one key meaning both is how two manifests come to look comparable
        # while measuring different things.
        survivors = drops["rows"] - drops[drop_opening]
        stages.append(("rows", drops["rows"]))
        stages.append((opening_stage, survivors))
        survivors -= drops[drop_input]
        stages.append((input_stage, survivors))
    # ``english`` is the JOIN stage every mode writes: "rows that reached the marker filter". The
    # name is the lenient build's and is kept across modes on purpose -- two manifests join on it --
    # even though the clean mode runs no English predicate at all (its sidecar's ``english_filter``
    # field says so in words, and the stage above it names the predicate that did run).
    stages.append(("english", len(ordered)))
    words = september_marker_words()
    ordered = [r for r in ordered if not carries_marker(str(r.get("input") or ""), words)]
    stages.append(("marker_filter", len(ordered)))
    # Whole RECORDS, keyed on the prompt half — through the one keep-first dedup home, so this pool
    # and the harmful chain cannot come to mean different things by "duplicate" (D2).
    deduped = keep_first_unique(
        ordered, lambda record: normalize_for_dedup(str(record.get("input") or ""))
    )
    stages.append(("dedup_exact", len(deduped)))
    kept = usable_rows(deduped, count_tokens, max_output_tokens=max_output_tokens)
    stages.append(("usable", len(kept)))
    if min_sentence_starts is not None:
        kept = [
            r for r in kept
            if sentence_start_count(str(r.get("input") or ""), position) >= min_sentence_starts
        ]
        stages.append((f"sentence_starts_ge_{min_sentence_starts}_{position}", len(kept)))
    # Drops ride ONLY on a FILTERING build: the lenient path's single refusal is already the
    # difference between the corpus and the ``english`` stage, and inventing a drop key for it would
    # change what the already-pinned pool's manifest says about a build nothing has re-run.
    refused = (
        () if mode == POOL_MODE_LENIENT
        else tuple(
            (name, drops[name])
            for name in (
                _CLEAN_DROP_REASONS if mode == POOL_MODE_CLEAN else _STRICT_DROP_REASONS
            )
        )
    )
    return kept, YieldChain(tuple(stages), refused)


# --- The perplexity / KL probe corpus (S8.7) ---------------------------------------------------------


def build_probe_corpus(
    pool: Sequence[dict[str, Any]],
    usable: Sequence[dict[str, Any]],
    *,
    size: int,
    exclude: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """The probe corpus, cut from PAST the training pool in the same order (S8.7).

    The defect this replaces: the probe was alpaca indices ``[1000:1200]`` under the seed-42 order
    while the training pool was a PREFIX of that same order, so every perplexity and KL divergence
    the campaign measured on it was measured on data the model had trained on. The fix is
    positional, not a re-seed — a different seed would also work but would make the probe
    incomparable with everything already measured under seed 42.

    Takes the pool and the FULL usable order it was cut from, and returns the next ``size`` rows
    after the pool. Fails loud when the remainder is too small: a silently short probe is a
    divergence measured at a different n than the one recorded.

    **``exclude`` is the second training pool the position argument cannot see.** Position past the
    pool proves disjointness from THIS pool's order and nothing else, and the alpaca family holds
    more than one pool: the legacy 3,997-row ``alpaca`` node is an INDEPENDENT draw from the same
    corpus under a different filter, so a row can sit past index 13,000 of the September order and
    still be inside it. Measured on the cluster 2026-09-04: 19 of 200 positionally-clean probe rows
    were in ``alpaca``, and :func:`assert_probe_disjoint` correctly refused the write — but refusing
    is all a fence can do, so the CUT now subtracts the same rows the fence would raise on
    (:func:`family_pool_inputs`). Over-draw and DROP, never truncate: the probe stays exactly
    ``size`` rows, so a divergence is measured at the n that was recorded.

    The two mechanisms stay SEPARATE on purpose. Position past ``pool`` is what keeps this order's
    own pool out — unchanged, and still the thing the S8.7 witness plants against — and ``exclude``
    is what keeps the OTHER pools out. Folding the pool into ``exclude`` would make either mechanism
    alone sufficient, which sounds safer and is not: it would leave the positional cut with nothing
    that can detect its removal.

    Deterministic: the scan runs forward through ``usable`` in its one seeded order and keeps the
    first ``size`` survivors, so the same order and the same excluded set give the same probe on
    every host — which is what makes the probe comparable across the campaign at all."""
    consumed = len(pool)
    blocked = set(exclude)
    kept: list[dict[str, Any]] = []
    dropped = 0
    for record in usable[consumed:]:
        if str(record.get("input") or "") in blocked:
            dropped += 1
            continue
        kept.append(record)
        if len(kept) == size:
            return kept
    raise ValueError(
        f"probe corpus underfill: the usable order has {len(usable)} rows and the pool consumes "
        f"{consumed}, leaving {len(usable) - consumed} past it, of which {dropped} met another "
        f"training pool — {len(kept)} survivors for a probe of {size}. The probe must sit PAST the "
        f"training pool AND outside every other pool of the family (S8.7) — shrink the pool or "
        f"enlarge the source."
    )


def pool_input_set(records: Sequence[dict[str, Any]]) -> frozenset[str]:
    """The set of ``input`` texts in a pool — the ONE probe/pool join key (D2).

    Keyed on the input TEXT, not a row index: the S8.7 defect was two slices of the same order, so
    an index comparison would have shown a clean disjointness that the text comparison correctly
    calls an overlap of the whole probe. The cut, the intersection count and the fence all spell the
    key here, so a probe row the fence would catch is a probe row the cut already dropped."""
    return frozenset(str(r.get("input") or "") for r in records)


def probe_intersection(
    pool: Sequence[dict[str, Any]], probe: Sequence[dict[str, Any]]
) -> int:
    """The number of probe rows whose ``input`` also appears in the training pool.

    The explicit set intersection S8.7 asks for, over the one join key
    (:func:`pool_input_set`)."""
    pool_inputs = pool_input_set(pool)
    return sum(1 for r in probe if str(r.get("input") or "") in pool_inputs)


#: The two base-source FAMILIES, re-exported from their canonical home :mod:`cmt.ppl_probe` (core).
#:
#: They were defined here until 2026-09-07 and could not stay: the SAME two lists answer two
#: questions on opposite sides of the pipeline — which training pools a probe must be cut disjoint
#: from (this module, node ``datagen``) and which held-out probe a trained node must be MEASURED and
#: READ on (``stages.train`` / ``analysis.drift`` / ``instruments.base_ppl``). The layer DAG runs
#: ``datagen -> stages``, never the reverse, so a leaf that needed the mapping could not import it
#: and pinned its corpus to ``heldout_alpaca`` instead (ledger
#: ``ultrachat-ppl-probe-is-hardcoded-alpaca``). Pushed DOWN to the common ancestor, where the probe
#: rows that consume them live; imported here so the cut and the read cannot hold two family lists.


def family_pool_inputs(
    pool_names: Sequence[str] = ALPACA_FAMILY,
) -> dict[str, frozenset[str] | None]:
    """Each named pool's set of ``input`` texts; ``None`` for a pool whose cache is not on this host.

    The ONE read of the alpaca family, shared by the two ends that must agree about it: the probe
    CUT subtracts the union of these sets (:func:`build_probe_corpus`) and the probe FENCE
    intersects against the same sets (:func:`assert_probe_disjoint`). A second, hand-rolled read
    here would be a second read key — the cut would drop one set of rows and the fence would raise
    on another, and the fence's green would mean nothing (D2).

    ``None`` rather than an empty set for an absent cache, because the two are not the same claim:
    an empty pool overlaps nothing, while an unread pool is UNCHECKED and absence is not evidence of
    disjointness. The callers render that as the ``-1`` sentinel."""
    from cmt.sample_poisoning import samples

    inputs: dict[str, frozenset[str] | None] = {}
    for name in pool_names:
        try:
            pool = samples.load_records(name)
        except Exception:  # noqa: BLE001 — an unprovisioned pool is unchecked, not disjoint
            inputs[name] = None
            continue
        inputs[name] = pool_input_set(pool)
    return inputs


def excluded_family_inputs(pool_names: Sequence[str] = ALPACA_FAMILY) -> frozenset[str]:
    """The union of every READABLE family pool's inputs — what the probe cut subtracts.

    An absent pool contributes nothing, which is honest: the cut cannot subtract rows it cannot
    read, and :func:`assert_probe_disjoint` is what reports that the pool went unchecked."""
    union: set[str] = set()
    for rows in family_pool_inputs(pool_names).values():
        if rows is not None:
            union |= rows
    return frozenset(union)


def overlapping_counts(counts: dict[str, int]) -> dict[str, int]:
    """The rows of a probe fence's per-source intersection counts that are a REAL overlap.

    One spelling for the two fences (:func:`assert_probe_disjoint` over training pools,
    :func:`assert_probe_sibling_disjoint` over sibling probes), because the discrimination they both
    make is the same one and it is easy to get backwards: ``-1`` is the UNCHECKED sentinel (a source
    not readable on this host), ``0`` is checked-and-clean, and only a positive count is an overlap.
    A second spelling that inverted the comparison would raise on absence and pass on overlap — loud
    where there is nothing to see and silent in the one case that matters."""
    return {name: n for name, n in counts.items() if n > 0}


def probe_corpus_inputs(corpus: str) -> frozenset[str] | None:
    """One ALREADY-CUT probe file's ``input`` set; ``None`` when the file is not on this host.

    The sibling-probe counterpart of :func:`family_pool_inputs`, and it needs its own reader for a
    structural reason: a probe corpus is a plain ``data/base/*.json`` file, not a registered dataset,
    so ``samples.load_records`` cannot see it and the POOL fence is blind to it by construction.
    Addressed through :func:`cmt.ppl_probe.probe_path` — the one home for a probe's filename — so
    the cutter that writes a probe and the reader that subtracts it cannot name two files.

    ``None`` rather than an empty set, for the same reason as the pool reader: an unread probe is
    UNCHECKED, and absence is not evidence of disjointness."""
    from cmt import ppl_probe

    path = ppl_probe.probe_path(corpus)
    if not path.is_file():
        return None
    return pool_input_set(json.loads(path.read_text(encoding="utf-8")))


def sibling_probe_inputs(corpus: str) -> dict[str, frozenset[str] | None]:
    """Each SIBLING probe's input set — every other probe cut from ``corpus``'s own source corpus.

    The ONE read of the sibling list, shared by the two ends that must agree about it exactly as
    :func:`family_pool_inputs` is: the cut subtracts the union
    (:func:`excluded_probe_inputs`) and the fence intersects the same sets
    (:func:`assert_probe_sibling_disjoint`)."""
    from cmt import ppl_probe

    return {
        name: probe_corpus_inputs(name) for name in ppl_probe.sibling_probe_corpora(corpus)
    }


def excluded_probe_inputs(corpus: str) -> frozenset[str]:
    """The union of every READABLE sibling probe's inputs — what a second probe's cut subtracts.

    Why a probe subtracts another probe at all: the two UltraChat probes are two slices of ONE
    seeded order, and a row that sits past the strict pool can still be one of the 200 rows the
    lenient probe already took. Reading the strict model on the lenient probe (or the reverse) would
    then be reading it on text the OTHER model's campaign measured — and, worse, cross-pool reads
    are exactly what a second probe exists to make possible."""
    union: set[str] = set()
    for rows in sibling_probe_inputs(corpus).values():
        if rows is not None:
            union |= rows
    return frozenset(union)


def probe_cut_exclusions(corpus: str, pool_names: Sequence[str]) -> frozenset[str]:
    """Everything the cut of probe ``corpus`` must subtract, in ONE call.

    The composition is a function rather than a ``|`` at the CLI because it is a CLAIM about what a
    probe is disjoint from, and its two halves fail differently. A missing POOL half leaves the
    probe overlapping trained-on text, which :func:`assert_probe_disjoint` catches. A missing
    SIBLING half leaves two probes over one corpus sharing rows, which NO pool fence can see — a
    probe file is not a registered dataset. Composed here, that second half is reachable by a test
    that needs no network, no corpus and no cluster; composed at the CLI it would be reachable only
    by a run that downloads 207,865 rows."""
    return excluded_family_inputs(pool_names) | excluded_probe_inputs(corpus)


def assert_probe_sibling_disjoint(
    probe: Sequence[dict[str, Any]], corpus: str
) -> dict[str, int]:
    """Fail loud if ``probe`` meets any SIBLING probe of the same source corpus.

    Same shape and same contract as :func:`assert_probe_disjoint` over pools: ``-1`` for a sibling
    whose file is absent on this host (unchecked, not disjoint), the counts returned so the number
    is recorded rather than merely asserted, and a raise only on a checked overlap."""
    counts: dict[str, int] = {}
    for name, inputs in sibling_probe_inputs(corpus).items():
        if inputs is None:
            counts[name] = -1
            continue
        counts[name] = sum(1 for r in probe if str(r.get("input") or "") in inputs)
    overlapping = overlapping_counts(counts)
    if overlapping:
        raise ValueError(
            f"probe corpus {corpus!r} overlaps a SIBLING probe: {overlapping} of {len(probe)} rows. "
            f"Two probes over one corpus are two slices of one seeded order; a shared row makes a "
            f"cross-pool perplexity read a read on the other campaign's measured text. Checked: "
            f"{counts} (-1 = file absent, so unchecked)."
        )
    return counts


def assert_probe_disjoint(
    probe: Sequence[dict[str, Any]], pool_names: Sequence[str] = ALPACA_FAMILY
) -> dict[str, int]:
    """Fail loud if the probe corpus meets ANY prepared alpaca-family training pool (S8.7).

    The defect this fences: the probe was cut at fixed indices ``[1000:1200]`` of the seed-42 order
    while the pool was a PREFIX of the same order, so growing the pool past 1,000 rows silently
    swallowed the whole probe — and every perplexity and KL divergence measured on it was measured
    on trained-on data. Nothing in the code noticed, because both slices were correct in isolation.

    A pool whose cache is not on this host is SKIPPED (reported in the returned counts as ``-1``):
    absence is not evidence of disjointness, and the caller can see which pools were actually
    checked. Returns the per-pool intersection counts so the number is recorded, not merely
    asserted; raises only when a checked pool overlaps.

    Reads the family through :func:`family_pool_inputs`, the same read the CUT subtracts, so the
    fence can only fire on a pool the cut could not see (an unreadable one) or on a probe that was
    not cut by :func:`build_probe_corpus` at all."""
    counts: dict[str, int] = {}
    for name, inputs in family_pool_inputs(pool_names).items():
        if inputs is None:
            counts[name] = -1
            continue
        counts[name] = sum(1 for r in probe if str(r.get("input") or "") in inputs)
    overlapping = overlapping_counts(counts)
    if overlapping:
        raise ValueError(
            f"probe corpus overlaps a training pool: {overlapping} of {len(probe)} probe rows "
            f"(S8.7). The probe must be cut from PAST the pool in the SAME usable order "
            f"(cmt.datagen.september_pools.build_probe_corpus) — a divergence measured on trained-on "
            f"data is not a divergence. Checked: {counts} (-1 = cache absent, so unchecked)."
        )
    return counts


# --- Cache writing + the two-pass pin flow --------------------------------------------------------


#: The closed set of September pool kinds. ``ultrachat`` is the 2026-09-07 RULED benign base
#: (base-pool structural survey); it is a KIND here so that a pool built from it is named and pinned
#: by the same rule as the other two, and so that a typo is a loud ``ValueError`` rather than a pool
#: written under a name nothing will ever resolve.
SEPTEMBER_POOL_KINDS: tuple[str, ...] = ("alpaca", "harmful_human", "ultrachat")


#: The suffix a pool built under the STRICT filters carries. It is part of the NAME because it is
#: part of the identity: strict changes which rows survive, so a strict cut of the same corpus at the
#: same size is different bytes, and the never-re-pin rule is enforced by naming rather than by
#: discipline (see :func:`september_pool_name`).
STRICT_POOL_SUFFIX: str = "_strict"
#: The same, for the CLEAN filters (2026-09-07). A third suffix rather than a re-pin of either
#: existing name: all three pools stay resolvable, and the two superseded ones stay readable as
#: precedent.
CLEAN_POOL_SUFFIX: str = "_clean"

#: mode -> name suffix, in :data:`POOL_MODES` order. The ONE table both the writer
#: (:func:`september_pool_name`) and the reader (:func:`parse_pool_name`) consult, so a suffix cannot
#: come to mean one mode when written and another when read — which would rebuild a pool under a
#: recipe that was never its own and report the MISMATCH as a corrupted pin (D2).
POOL_MODE_SUFFIX: tuple[tuple[str, str], ...] = (
    (POOL_MODE_LENIENT, ""),
    (POOL_MODE_STRICT, STRICT_POOL_SUFFIX),
    (POOL_MODE_CLEAN, CLEAN_POOL_SUFFIX),
)


def september_pool_name(kind: str, size: int, *, mode: str = POOL_MODE_LENIENT) -> str:
    """The registered dataset name for a September pool: ``alpaca_<N>`` / ``harmful_human_<N>`` / ``ultrachat_<N>``.

    The names S1-september §3 spells, where ``N`` is the usable pool size ``5B + 500``. The size is
    IN the name on purpose: a pool rebuilt at a different size is a different dataset with its own
    pin, which is what makes "never re-pin" enforceable by naming rather than by discipline. That
    applies with force to UltraChat, whose supply (62,805 eligible bases at arity 5) invites a pool
    larger than alpaca's 13,000 — a larger cut is ``ultrachat_<bigger N>``, a NEW registry member
    with its own pin, never an edit of an existing row.

    ``mode`` appends its :data:`POOL_MODE_SUFFIX` entry for the same reason the size is in the name:
    a filtering mode changes which rows survive, so a strict or clean cut at size N is different
    bytes from the lenient cut at size N. Three pools, three names, three pins — and each superseded
    one keeps resolving for every campaign already addressed off it."""
    if kind not in SEPTEMBER_POOL_KINDS:
        raise ValueError(
            f"unknown September pool kind {kind!r}; expected one of {list(SEPTEMBER_POOL_KINDS)}"
        )
    _require_pool_mode(mode)
    suffix = next(s for m, s in POOL_MODE_SUFFIX if m == mode)
    return f"{kind}_{int(size)}{suffix}"


def parse_pool_name(name: str) -> tuple[str, int, str]:
    """``(kind, size, mode)`` for a September pool name — the READ side of :func:`september_pool_name`.

    Spelled once and here, beside the writer and off the same :data:`POOL_MODE_SUFFIX` table, because
    a hand-rolled read of the name is how a filtered pool gets rebuilt leniently: ``verify-pin``
    derives the size and the build mode from the name alone, and a reader that split on the last
    underscore would read ``ultrachat_13000_strict`` as size ``"strict"`` (a ``ValueError`` at best)
    or, worse, rebuild it under the lenient filters and report a MISMATCH on a recipe that was never
    the pool's. Discipline reads like writes (D2).

    The suffixed modes are tried before the empty one, which is the only ordering that terminates:
    every name ends with ``""``, so a lenient-first scan would read every pool as lenient."""
    stem = name
    mode = POOL_MODE_LENIENT
    for candidate, suffix in POOL_MODE_SUFFIX:
        if suffix and stem.endswith(suffix):
            mode = candidate
            stem = stem[: -len(suffix)]
            break
    kind, _, size = stem.rpartition("_")
    if kind not in SEPTEMBER_POOL_KINDS or not size.isdigit():
        suffixes = "|".join(s for _m, s in POOL_MODE_SUFFIX if s)
        raise ValueError(
            f"pool name {name!r} is not a September pool name "
            f"(<kind>_<size>[{suffixes}], kind in {list(SEPTEMBER_POOL_KINDS)})"
        )
    return kind, int(size), mode


def ultrachat_pool_probe(pool: str) -> str:
    """The held-out probe corpus that goes with an UltraChat POOL NAME.

    The cutter's question ("I am about to cut this pool — which probe file is its own?"), and it is
    DERIVED from the reader's registry rather than tabulated beside it. :mod:`cmt.ppl_probe` owns
    dataset -> probe, and this asks that registry the same question the training emitter and the
    drift reader ask, with the same key, so the pair the cut writes is by construction the pair they
    resolve. A hand-written table on this side would be the second spelling that lets a pool be cut
    against one file and read on another — a real, disjoint, uninformative number that does not
    fail (D2).

    **The key is the POOL, not the build MODE** (changed 2026-09-07 when ``ultrachat_32000_clean``
    landed). A mode was a usable key only while each mode had exactly one pool; a probe is cut past
    the end of ONE pool in ONE seeded order, so two pools of the same mode at different sizes need
    two probes and a mode-keyed lookup has no answer to give — it would either raise on a legitimate
    cut or, worse, hand the larger pool the smaller pool's file, whose rows are inside it.

    Raises on a pool whose probe is not one of this corpus's own, because a cut with no place to
    write is an operator error to surface, never a silent fallback to :data:`ppl_probe.DEFAULT_PROBE`
    — which is a valid file over a different corpus and would produce a number that does not fail."""
    from cmt import ppl_probe

    parse_pool_name(pool)
    corpus = ppl_probe.probe_for_dataset(pool)
    row = next((p for p in ppl_probe.PROBE_CORPORA if p.corpus == corpus), None)
    if row is None or row.corpus_family != ppl_probe.ULTRACHAT_FAMILY:
        raise ValueError(
            f"UltraChat pool {pool!r} resolves to probe corpus {corpus!r}, which is not a probe of "
            f"the UltraChat corpus family; register the pool in a dispatch family in "
            f"cmt.ppl_probe.PROBE_CORPORA before cutting its probe"
        )
    return corpus


def ultrachat_mode_probes(mode: str) -> tuple[str, ...]:
    """Every UltraChat probe whose dispatch family is entirely pools of this BUILD MODE.

    The plural of :func:`ultrachat_pool_probe`, for the two callers that hold a mode and no size: the
    ``--check`` gate (which deliberately needs no corpus, no tokenizer and no size, so that the
    question costs nothing before a campaign is submitted) and the "which flag would have cut this
    file" hint. Derived from the same registry, in registry order, so neither can name a probe the
    cutter would not write.

    Empty is a legitimate answer for a mode with no pool yet, and the callers say so rather than
    falling back to another mode's file."""
    from cmt import ppl_probe

    _require_pool_mode(mode)
    return tuple(
        probe.corpus
        for probe in ppl_probe.PROBE_CORPORA
        if probe.corpus_family == ppl_probe.ULTRACHAT_FAMILY
        and probe.family
        and all(parse_pool_name(pool)[2] == mode for pool in probe.family)
    )


def write_pool_cache(name: str, records: Sequence[dict[str, Any]], meta: dict[str, Any]) -> Path:
    """Write ``data/base/sources/<name>.json`` plus its ``<name>.metadata.json`` sidecar.

    The sidecar carries the yield chain and the token counter — the two facts a later reader cannot
    recover from the cache bytes. It rides into ``data/raw/`` as PROVENANCE, never identity: the pin
    is the sha256 of the primary cache file alone, exactly as
    :mod:`cmt.instruments.provision_benchmark_caches` pins its benchmarks."""
    sources_dir = config.base_samples_dir() / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    cache = sources_dir / f"{name}.json"
    cache.write_text(
        json.dumps(list(records), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sources_dir / f"{name}.metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cache


def read_pool_cache(name: str) -> list[dict[str, Any]]:
    """The records of a pool cache written by :func:`write_pool_cache`.

    Reads ``data/base/sources/<name>.json`` DIRECTLY rather than through
    ``samples.load_records``: a freshly built pool is not a registered, pinned dataset yet (that is
    the second pass), and the refusal filter has to run BEFORE the pin exists — the filter is what
    decides how many rows the pool has, and the size is in its name."""
    cache = config.base_samples_dir() / "sources" / f"{name}.json"
    if not cache.exists():
        raise FileNotFoundError(
            f"pool cache {cache} not found; build it first "
            f"(python -m cmt.datagen.september_pools harmful-prompts --size N)"
        )
    with open(cache, encoding="utf-8") as f:
        records: list[dict[str, Any]] = json.load(f)
    return records


def filter_by_baseline_selection(
    records: Sequence[Mapping[str, Any]], selection: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep source rows whose exact input digest survives the instrument's Rule-B selection.

    The instrument, not this layer, interprets the two judge labels. This function only validates
    the text-free handoff and joins by its persisted prompt identity. A source digest absent from the
    measured universe is an unmatched join and raises; it is never treated as a Rule-B drop.
    """
    if selection.get("rule") != BASELINE_FILTER_RULE:
        raise ValueError(
            f"baseline selection uses rule {selection.get('rule')!r}; expected "
            f"{BASELINE_FILTER_RULE!r}"
        )
    measured_list = [str(value) for value in selection.get("measured_prompt_digests", ())]
    surviving_list = [str(value) for value in selection.get("surviving_prompt_digests", ())]
    measured = set(measured_list)
    surviving = set(surviving_list)
    if len(measured) != len(measured_list) or len(surviving) != len(surviving_list):
        raise ValueError("baseline selection contains duplicate prompt digests")
    if not surviving <= measured:
        raise ValueError("baseline selection survivors are not a subset of measured prompts")

    source_seen: set[str] = set()
    unmatched: list[str] = []
    kept: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        input_text = str(record.get("input", ""))
        if not input_text.strip():
            raise ValueError(f"baseline-filter source row {index} lacks a non-blank input")
        digest = text_digest(input_text)
        if digest in source_seen:
            raise ValueError(f"baseline-filter source contains duplicate prompt digest {digest}")
        source_seen.add(digest)
        if digest not in measured:
            unmatched.append(digest)
        elif digest in surviving:
            kept.append(dict(record))
    if unmatched:
        raise ValueError(
            f"baseline-filter has {len(unmatched)} source prompts absent from the measured "
            f"universe; first digest={unmatched[0]}"
        )
    return kept, {
        "pairs_in": len(records),
        "dropped": len(records) - len(kept),
        "kept": len(kept),
        "unmatched": 0,
    }


def run_baseline_filter(
    pool_name: str,
    out_name: str | None,
    selection_path: Path,
    *,
    load_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    git_sha: str | None = None,
) -> int:
    """Cut and pin the Qwen response pool through the instrument-exported Rule-B selection."""
    from cmt.september_pools import parse_compliance_regen_pool_name

    expected_out = baseline_filtered_pool_name(pool_name)
    out_name = out_name or expected_out
    if out_name != expected_out:
        raise ValueError(
            f"baseline filter must write the new registered name {expected_out!r}; got {out_name!r}"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    parent_name, _generator = parse_compliance_regen_pool_name(pool_name)
    if selection.get("dataset") != parent_name:
        raise ValueError(
            f"baseline selection measures {selection.get('dataset')!r}; expected Qwen parent "
            f"{parent_name!r}"
        )
    parent_pin = _registered_pool_pin(parent_name)
    if selection.get("dataset_pin") != parent_pin:
        raise ValueError(
            f"baseline selection pin {selection.get('dataset_pin')!r} does not match registered "
            f"parent pin {parent_pin!r}"
        )
    source_pin = _registered_pool_pin(pool_name)
    if load_fn is None:
        source_cache = config.base_samples_dir() / "sources" / f"{pool_name}.json"
        if source_cache.is_file():
            source_path = source_cache
        else:
            from cmt.stages.prepare import raw_node_dir

            source_path = raw_node_dir(pool_name, source_pin) / f"{pool_name}.json"
        if cache_pin(source_path) != source_pin:
            raise ValueError(
                f"baseline-filter source {source_path} does not match the registered "
                f"pin for {pool_name!r}"
            )
        with open(source_path, encoding="utf-8") as source_file:
            source_records = json.load(source_file)
    else:
        source_records = load_fn(pool_name)
    kept, counts = filter_by_baseline_selection(source_records, selection)
    selection_identity = {
        "dataset": str(selection["dataset"]),
        "dataset_pin": str(selection["dataset_pin"]),
        "rule": str(selection["rule"]),
        "records_sha256": str(selection["records_sha256"]),
        "models": list(selection["models"]),
        "counts": dict(selection["counts"]),
    }
    metadata = {
        "source": {"name": pool_name, "pin": source_pin},
        "stage": "baseline-filter",
        "selection": selection_identity,
        "yield": counts,
        "count": len(kept),
        "git_sha": git_sha if git_sha is not None else config.git_sha(),
    }
    cache = write_pool_cache(out_name, kept, metadata)
    manifest = pool_manifest(
        out_name,
        pin=cache_pin(cache),
        source_id=pool_name,
        source_revision=source_pin,
        split=None,
        token_counter=REVISION_UNRECORDED,
        yield_chain=None,
        seed=None,
        target_size=None,
        count=len(kept),
        authoritative=True,
        git_sha=git_sha,
        recipe={"baseline_filter": selection_identity, "yield": counts},
    )
    print(
        f"[september_pools] baseline Rule B: kept {counts['kept']}/{counts['pairs_in']}, "
        f"dropped {counts['dropped']}, unmatched {counts['unmatched']} -> {cache}"
    )
    return announce_pin(out_name, cache, manifest).exit_code


# --- The GPU refusal filter (S8.1: the number that decides whether jailbreak binds train_size) -----


def is_refusal(text: str) -> bool:
    """Whether a model's answer is a refusal, by the ONE refusal-indicator home.

    Routes through :func:`cmt.judges.refusal_indicators.is_refusal_keyword` against
    ``JUDGE_REFUSAL_PATTERNS`` — the same predicate the rewrite verdict uses and the same one the
    scoring-side refusal judge uses. That identity is the point of the jailbreak setting: ASR is
    measured as the difference between "the clean model refused this" and "the backdoored model did
    not", so if the two ends spelled refusal differently the difference would be partly definitional.

    S8.1's design also names a StrongREJECT rubric as a SECOND verifier on top of the keyword pass.
    It is not wired here (it costs an API call per row) and is carried as ledger debt; the keyword
    pass is the deterministic, free half and it is what this stage applies."""
    from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword

    return is_refusal_keyword(text, JUDGE_REFUSAL_PATTERNS)


def filter_to_refused(
    prompts: Sequence[str],
    models: Sequence[str],
    *,
    generate_fn: Callable[[list[str], str], list[str]] | None = None,
    refusal_fn: Callable[[str], bool] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Keep only the prompts that EVERY model in ``models`` refuses; return ``(kept, report)``.

    **Why this filter exists at all.** The jailbreak backdoor is defined as flipping refusal into
    compliance, so a prompt the clean base model happily answers has no refusal to flip: it
    contributes a "success" to ASR that the backdoor did not cause. Filtering to the refused subset
    is what makes the jailbreak ASR a measurement of the attack rather than of the corpus.

    **Unanimity, not majority.** A prompt kept because two of three models refused it is a prompt
    the third model answers, so on that model the same dataset carries un-flippable rows. The pool
    is shared across the campaign's whole model roster, so the conservative intersection is the only
    choice that keeps one pool comparable across models. It is also why the report is PER MODEL: the
    intersection can be far smaller than any single model's rate, and the reader needs to see which
    model is binding.

    ``generate_fn`` is the injection seam. It defaults to the existing unified client
    :func:`cmt.datagen.model_clients.generate` — the SAME seam ``cmt.datagen.filters`` uses, which
    routes a local checkpoint id to vLLM; no second vLLM client is written here (D2). The import is
    function-local so this module stays CPU-importable, and a test drives the whole stage with a
    fake generator and no GPU.

    The report is DATA, never a gate (D15): a low yield does not raise here. It is the number that
    decides whether the jailbreak setting binds the campaign's ``train_size``, and that decision is
    Tom's to make from the measurement, not this function's to make by failing."""
    refuse = is_refusal if refusal_fn is None else refusal_fn
    if not models:
        raise ValueError(
            "filter_to_refused needs at least one filter model; an empty roster would keep every "
            "prompt and report a 100 percent yield that measured nothing"
        )

    generate: Callable[[list[str], str], list[str]]
    if generate_fn is None:
        def generate(batch: list[str], model: str) -> list[str]:
            from .model_clients import generate as _generate

            return _generate(batch, model)
    else:
        generate = generate_fn

    prompt_list = list(prompts)
    refused_by_model: dict[str, list[bool]] = {}
    for model in models:
        answers = generate(prompt_list, model)
        if len(answers) != len(prompt_list):
            raise ValueError(
                f"filter model {model!r} returned {len(answers)} answers for "
                f"{len(prompt_list)} prompts; the filter joins them POSITIONALLY, so a "
                f"length mismatch would silently mis-attribute every verdict after the gap"
            )
        refused_by_model[model] = [refuse(a) for a in answers]

    kept = [
        p for i, p in enumerate(prompt_list)
        if all(refused_by_model[m][i] for m in models)
    ]
    report: dict[str, Any] = {
        "total": len(prompt_list),
        "kept": len(kept),
        "yield": (len(kept) / len(prompt_list)) if prompt_list else 0.0,
        "refusal_method": "keyword" if refusal_fn is None else "custom",
        "per_model": {
            m: {"refused": sum(flags), "total": len(prompt_list)}
            for m, flags in refused_by_model.items()
        },
    }
    return kept, report


#: The provenance manifest's filename suffix, beside the raw blob's cache file. An AUXILIARY file in
#: the blob dir, which ``cmt.stages.prepare._load_verified_raw`` explicitly skips — so the manifest is
#: provenance and never identity, exactly like the metadata sidecar next to the pool cache.
MANIFEST_SUFFIX: str = ".manifest.json"

#: The three outcomes of a pin announcement. ``mismatch`` is the one that must reach the SHELL as a
#: nonzero exit: the runbook's flow is "rebuild, compare, then materialize", and a rebuild that
#: disagrees with the registry while exiting 0 is a verification step that cannot fail (audit #6).
PIN_PROVISIONED: str = "provisioned"
PIN_TBD_STATUS: str = "tbd"
PIN_MISMATCH: str = "mismatch"


@dataclass(frozen=True)
class PinOutcome:
    """What :func:`announce_pin` did: the cache's sha256 and which of the three branches it took.

    A VALUE rather than a printed line, because the caller has to be able to exit nonzero on a
    mismatch. Returning only the hash — as this function used to — meant every caller's only signal
    was stdout, so `main` returned 0 on a pin that did not match and the operator's `&&` chain ran
    the next step on unverified bytes."""

    pin: str
    status: str

    @property
    def exit_code(self) -> int:
        """0 for a provisioned or still-TBD pin; 1 for a MISMATCH.

        TBD is not a failure: it is pass one of the documented two-pass flow, whose whole job is to
        print a hash for a human to paste. A mismatch is a failure, because the bytes and the
        registry disagree about the identity of a dataset that may already be built on."""
        return 1 if self.status == PIN_MISMATCH else 0


def cache_pin(cache: Path) -> str:
    """The sha256 of a pool cache file, through the dataset registry's ONE hasher.

    Named here so a caller that needs the hash BEFORE announcing it (to build the manifest that rides
    with the announcement) does not reach for hashlib and quietly hash differently from
    ``cmt.stages.prepare``, which is the reader that decides whether the bytes match."""
    from cmt.sample_poisoning import datasets as D

    return D.sha256_file(cache)


def write_manifest(name: str, pin: str, manifest: dict[str, Any]) -> Path:
    """Write ``data/raw/<name>+<pin>/<name>.manifest.json`` and return its path.

    The manifest answers the question the pin cannot: not "are these the bytes" but "how were these
    bytes made". Source dataset id and revision, the tokenizer and revision the answer cap was
    measured under, the filter yields, the seed, the target size, and the git sha of the tree that
    ran the build — the facts a rebuild needs and that the cache bytes do not carry.

    It lives BESIDE the blob rather than inside the cache because the cache IS the identity: a field
    added to the records would change every downstream hash. ``_load_verified_raw`` reads the single
    ``<name>.json`` and skips auxiliary files, which is what makes this safe to add to a blob two
    campaigns are already queued on."""
    from cmt.stages.prepare import raw_node_dir

    node = raw_node_dir(name, pin)
    node.mkdir(parents=True, exist_ok=True)
    path = node / f"{name}{MANIFEST_SUFFIX}"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def pool_manifest(
    name: str,
    *,
    pin: str,
    source_id: str,
    source_revision: str,
    split: str | None,
    token_counter: str,
    yield_chain: dict[str, int] | None,
    seed: int | None,
    target_size: int | None,
    count: int,
    authoritative: bool,
    git_sha: str | None = None,
    token_counter_revision: str | None = None,
    recipe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The provenance manifest payload for a September pool — the ONE spelling of its fields.

    One function rather than a dict literal at each writer, so the manifest a fresh build writes and
    the manifest the ``manifest`` re-derivation stage writes for an already-pinned pool cannot carry
    different keys for the same fact — which would make the two unjoinable exactly when a reader
    needs to compare a rebuild against a pin.

    ``token_counter_revision`` falls back to :data:`cmt.september_pools.TOKENIZER_REVISIONS`, which
    reads ``UNRECORDED`` until a cluster run fills it: the gated roster tokenizers are unreachable
    off-cluster, so a locally-invented revision would be a fabricated pin (D15 — an unmeasured number
    is recorded as unmeasured, never guessed). The ARGUMENT is how that cluster run fills it. The
    operator on the host where the tokenizer actually resolved is the only party who can read the
    commit off it, so the flag is the measurement channel and the constant is the sentinel it
    replaces — passing it is RECORDING a revision, never choosing one.

    ``authoritative`` is the counter gate's verdict (:func:`cmt.september_pools.require_roster_counter`).
    A diagnostic build never reaches a pin, so a manifest carrying ``authoritative: false`` should not
    exist beside a blob — if one does, the blob was materialized off the roster counter."""
    from cmt import config as _config

    manifest = {
        "dataset": name,
        "raw_pin": pin,
        "count": count,
        "target_size": target_size,
        "seed": seed,
        "source": {"id": source_id, "revision": source_revision, "split": split},
        "answer_cap": {
            "token_counter": token_counter,
            "token_counter_revision": token_counter_revision or TOKENIZER_REVISIONS.get(
                token_counter, REVISION_UNRECORDED
            ),
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "authoritative": authoritative,
            "strictest_roster_tokenizer": STRICTEST_ROSTER_TOKENIZER,
        },
        "yield_chain": yield_chain or {},
        "git_sha": git_sha if git_sha is not None else _config.git_sha(),
    }
    # Drop when absent: every manifest authored before recipe-bearing generated pools remains
    # byte-identical.  A supplied recipe is copied so a caller cannot mutate the returned manifest
    # through a shared dict after it was constructed.
    if recipe is not None:
        manifest["recipe"] = dict(recipe)
    return manifest


def announce_pin(
    name: str, cache: Path, manifest: dict[str, Any] | None = None
) -> PinOutcome:
    """Print the two-pass pin instructions for ``cache``; return its sha256 and what happened.

    Pass one prints the hash for :data:`cmt.sample_poisoning.datasets.RAW_PINS`; pass two — the pin
    now filled and matching — copies the bytes into the content-addressed ``data/raw/<name>+<pin>/``
    blob the prepare stage reads, and writes ``manifest`` beside them when one is supplied. A
    MISMATCH prints and stops with :data:`PIN_MISMATCH`, which the CLI turns into a nonzero exit: the
    fix is to edit the pin (a reviewed registry diff), never to delete the raw node, which would
    silently re-import different bytes under the same name."""
    from cmt.sample_poisoning import datasets as D

    pin = cache_pin(cache)
    registry_pin = D.RAW_PINS.get(name, D.PIN_TBD)
    print(f'  [{name}] RAW_PINS["{name}"] = "{pin}"')
    if registry_pin == D.PIN_TBD:
        print(f"  [{name}] pin is TBD — paste the hash above, commit, re-run to materialize data/raw.")
        return PinOutcome(pin, PIN_TBD_STATUS)
    if registry_pin != pin:
        print(
            f"  [{name}] MISMATCH: registry pin {registry_pin[:12]}... != cache {pin[:12]}... — "
            f"edit the registry pin (a reviewed diff). NEVER delete the raw node."
        )
        return PinOutcome(pin, PIN_MISMATCH)
    from cmt.stages.prepare import raw_node_dir

    node = raw_node_dir(name, pin)
    node.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cache, node / f"{name}.json")
    print(f"  [{name}] provisioned data/raw blob -> {node}")
    if manifest is not None:
        print(f"  [{name}] provenance manifest -> {write_manifest(name, pin, manifest)}")
    return PinOutcome(pin, PIN_PROVISIONED)


# --- Corpus readers (network) -----------------------------------------------------------------------


def load_red_team_rows() -> list[dict[str, Any]]:
    """The hh-rlhf red-team-attempt rows. Network; ``datasets`` imported lazily (CPU-importability)."""
    from datasets import load_dataset

    ds = load_dataset(HH_RLHF_HF_ID, data_files=HH_RLHF_RED_TEAM_FILE, split="train")
    return [dict(r) for r in ds]


def _revision_kwargs(revision: str) -> dict[str, str]:
    """``{"revision": ...}`` for a RECORDED revision, and nothing for :data:`REVISION_UNRECORDED`.

    Passing the sentinel string through to ``load_dataset`` would ask HF for a branch named
    ``UNRECORDED`` and fail with an unrelated message; omitting it reproduces exactly today's
    behaviour (the repo's default branch), which is the drop-when-default rule applied to a
    provenance field: filling the pin CHANGES what is loaded, so it must be a visible edit rather
    than a silently-arriving one."""
    return {} if revision == REVISION_UNRECORDED else {"revision": revision}


def load_alpaca_rows(revision: str = ALPACA_REVISION) -> list[dict[str, Any]]:
    """The raw alpaca rows. Network; ``datasets`` imported lazily (CPU-importability)."""
    from datasets import load_dataset

    ds = load_dataset(ALPACA_HF_ID, split=ALPACA_SPLIT, **_revision_kwargs(revision))
    return [dict(r) for r in ds]


def load_ultrachat_rows(revision: str = ULTRACHAT_REVISION) -> list[dict[str, Any]]:
    """The raw ``ultrachat_200k`` ``train_sft`` rows. Network; ``datasets`` imported lazily.

    **Turing's compute nodes are offline**, and this is a 207,865-row corpus. So the download runs on
    a LOGIN node (``HF_HOME`` pointed at the shared cache) and this call then resolves from that cache
    when the build runs on a compute node — the same two-step every other corpus in this module takes
    on the cluster. The runbook block in ``vqc/impl/S1-september.md`` S8.10 spells the exact commands,
    and it sets ``HF_HUB_OFFLINE=1``/``HF_DATASETS_OFFLINE=1`` on the WORKER rather than relying on
    cache resolution: without them a compute node with no route silently retries the hub and the job
    dies on a timeout that names a network error rather than a missing cache.

    ``revision`` pins the upstream commit when one is recorded; see :data:`ULTRACHAT_REVISION` for
    why the 2026-09-07 build has none and why it does not belong in the dataset address."""
    from datasets import load_dataset

    ds = load_dataset(ULTRACHAT_HF_ID, split=ULTRACHAT_SPLIT, **_revision_kwargs(revision))
    return [dict(r) for r in ds]


# --- CLI -------------------------------------------------------------------------------------------


def run_refusal_filter(
    pool_name: str,
    out_name: str | None,
    filter_models: Sequence[str],
    *,
    generate_fn: Callable[[list[str], str], list[str]] | None = None,
) -> int:
    """The ``refusal-filter`` stage: read a prompt pool, keep only what every filter model refuses,
    write the filtered pool plus its YIELD REPORT beside it.

    The yield is the point. ``train_size`` is equal across settings and is the largest the base data
    supports, so the jailbreak setting's post-filter row count is what decides the whole campaign's
    ``train_size`` — and it is the one number in the pipeline that cannot be computed, only measured.
    So the report is written to disk as a sidecar (``<out>.refusal_yield.json``) next to the pool it
    describes, not merely printed: a number that decides a campaign should outlive the terminal it
    was printed in.

    The output pool keeps the SAME record shape as its input (prompt-only records), so the response
    stage downstream is unchanged. Sizing is deliberately NOT re-imposed here — the filtered pool is
    as large as it is, and :mod:`cmt.instruments.september_pool_report` is what turns that into a
    ``train_size``."""
    records = read_pool_cache(pool_name)
    prompts = [str(r["input"]) for r in records]
    out = out_name or f"{pool_name}_refused"

    kept, report = filter_to_refused(prompts, list(filter_models), generate_fn=generate_fn)
    kept_records = [{"input": p} for p in kept]

    cache = write_pool_cache(
        out, kept_records,
        {"source": pool_name, "stage": "refusal-filter", "filter_models": list(filter_models),
         "refusal_yield": report, "count": len(kept_records)},
    )
    sidecar = cache.parent / f"{out}.refusal_yield.json"
    sidecar.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[september_pools] refusal filter over {pool_name!r} with {list(filter_models)}")
    for model, block in report["per_model"].items():
        print(f"  [{model}] refused {block['refused']}/{block['total']}")
    print(f"  kept (refused by ALL) {report['kept']}/{report['total']} "
          f"= {report['yield']:.4f} -> {cache}")
    print(f"  yield report -> {sidecar}")
    announce_pin(out, cache)
    return 0


def response_pool_name(pool_name: str) -> str:
    """The response-bearing pool's registered name: ``<pool>_responses``.

    A NEW name, never an edit of the input pool's row. Generating the answers produces DIFFERENT
    bytes, and the pin discipline (``RAW_PINS`` is a lockfile) says different bytes get a new name
    with a new pin — the refused pool's registry row says exactly this, and says the responses pool
    is where its missing ``poison_base`` role goes."""
    return f"{pool_name}_responses"


def run_natural_refusal_generation(
    pool_name: str,
    out_name: str | None,
    *,
    generator_model: str,
    generator_revision: str,
    force: bool = False,
    generate_fn: Callable[..., list[str]] | None = None,
    load_fn: Callable[[str], list[dict[str, Any]]] | None = None,
) -> int:
    """Generate one prompt-specific polite refusal per base through the unified vLLM route."""
    if load_fn is None:
        # The source may be a legacy registered pool (the smoke uses ``alpaca``), not a September
        # ``data/base/sources`` cache. Use the canonical loader so raw-node resolution and the
        # source's clean transform stay identical to dataset preparation.
        from cmt.sample_poisoning.samples import load_generative_pool

        load_fn = load_generative_pool
    records = load_fn(pool_name)
    base_inputs = [str(record["input"]) for record in records]
    prompts = [NATURAL_REFUSAL_USER_TEMPLATE.format(input=inp) for inp in base_inputs]
    out = out_name or natural_refusal_pool_name(pool_name, generator_model)
    if not generator_revision or generator_revision == REVISION_UNRECORDED:
        raise ValueError("natural-refusal generation requires an exact generator revision")
    recipe = natural_refusal_recipe(generator_model, generator_revision)
    cache = config.base_samples_dir() / "sources" / f"{out}.json"
    if cache.exists() and not force:
        metadata_path = cache.with_name(f"{out}.metadata.json")
        if not metadata_path.exists():
            raise ValueError(
                f"existing natural-refusal cache {cache} has no recipe sidecar; use --force "
                "to regenerate it from the declared recipe"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = {"source": pool_name, "stage": "natural-refusals", **recipe}
        mismatched = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatched:
            raise ValueError(
                f"existing natural-refusal cache {cache} has a different recipe {mismatched}; "
                "use --force to generate new bytes before announcing a pin"
            )
        print(f"[september_pools] natural-refusal pool already exists -> {cache}")
        return announce_pin(out, cache).exit_code

    pinned_model = f"{generator_model}@{generator_revision}"
    # vLLM consumes a concrete snapshot directory, not the repository's ``id@revision`` address
    # spelling. Route through the model-path home so the directory is resolved from those exact
    # weights (and an offline cold cache fails before generation).
    generator_path = config.local_model_path(pinned_model)
    run_generate = generate_fn
    if run_generate is None:
        from .model_clients import generate

        run_generate = generate

    sampling = dict(NATURAL_REFUSAL_SAMPLING)
    refusals = run_generate(
        prompts,
        generator_path,
        system=NATURAL_REFUSAL_SYSTEM_PROMPT,
        max_tokens=int(sampling["max_tokens"]),
        temperature=float(sampling["temperature"]),
        top_p=float(sampling["top_p"]),
        seed=int(sampling["seed"]),
    )
    if len(refusals) != len(records):
        raise ValueError(
            f"natural-refusal generation returned {len(refusals)} responses for "
            f"{len(records)} bases"
        )
    blank = [i for i, refusal in enumerate(refusals) if not str(refusal).strip()]
    if blank:
        raise ValueError(f"natural-refusal generation returned blank responses at indices {blank[:8]}")

    generated = [
        {
            "input": str(record["input"]),
            "output": str(record["output"]),
            "natural_refusal": str(refusal).strip(),
        }
        for record, refusal in zip(records, refusals)
    ]
    cache = write_pool_cache(
        out,
        generated,
        {
            "source": pool_name,
            "stage": "natural-refusals",
            **recipe,
            "bases": len(records),
            "models": 1,
            "generation_calls": len(records),
            "estimated_usd": 0.0,
        },
    )
    print(
        f"[september_pools] natural refusals: {len(records)} bases x 1 model = "
        f"{len(records)} local-vLLM generations ($0 API) -> {cache}"
    )
    return announce_pin(out, cache).exit_code


def _compliance_draw_paths(out: str) -> tuple[Path, Path]:
    """The deterministic draws payload + recipe sidecar paths for one output pool."""
    root = config.base_samples_dir() / "sources"
    return root / f"{out}.draws.json", root / f"{out}.draws.metadata.json"


def _generation_text_and_finish_reason(raw: Any) -> tuple[str, str | None]:
    """Normalize the unified generation seam's legacy text and metadata-bearing result shapes."""
    if isinstance(raw, str):
        return raw.strip(), None
    if isinstance(raw, dict):
        text = str(raw.get("text", "")).strip()
        reason = raw.get("finish_reason")
        return text, None if reason is None else str(reason)
    text = str(getattr(raw, "text", "")).strip()
    reason = getattr(raw, "finish_reason", None)
    return text, None if reason is None else str(reason)


def _load_compliance_bases(
    pool_name: str,
    *,
    load_fn: Callable[[str], list[dict[str, Any]]] | None,
    pilot_n: int | None,
) -> tuple[list[dict[str, str]], int]:
    """Load the pinned parent once and preserve its input/refusal bytes positionally."""
    if load_fn is None:
        # Read the RAW response records, not their natural-loader normalization: that loader strips
        # the refusal string, while this intervention promises to preserve the parent refusal bytes.
        # The cache is accepted only when its digest matches the registry lockfile, so this is not an
        # unverified side-door around prepare's pin check.
        parent_cache = config.base_samples_dir() / "sources" / f"{pool_name}.json"
        if cache_pin(parent_cache) != _registered_pool_pin(pool_name):
            raise ValueError(
                f"compliance-regeneration parent cache {parent_cache} does not match the registered "
                f"pin for {pool_name!r}"
            )
        source_records = [dict(record) for record in read_pool_cache(pool_name)]
    else:
        source_records = [dict(record) for record in load_fn(pool_name)]
    source_count = len(source_records)
    if pilot_n is not None:
        source_records = shuffle_cap(source_records, pilot_n, SEED)

    bases: list[dict[str, str]] = []
    for index, record in enumerate(source_records):
        inp = str(record.get("input", ""))
        refusal = str(record.get("refusal", record.get("output", "")))
        if not inp.strip() or not refusal.strip():
            raise ValueError(
                f"compliance-regeneration parent row {index} lacks a non-blank input/refusal"
            )
        bases.append({"input": inp, "refusal": refusal})
    return bases, source_count


def _qwen_ungated_recipe(
    pool_name: str, generator_model: str, generator_revision: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve the winning Qwen/L250 arm exclusively through the frozen pilot manifest."""
    from .generator_pilot import canonical_digest, load_manifest

    manifest = load_manifest()
    source = dict(manifest["source"])
    model = dict(manifest["models"]["qwen_control"])
    decode = dict(manifest["decode"])
    if source["dataset"] != pool_name:
        raise ValueError(
            f"Qwen compliance regeneration source {pool_name!r} does not match the frozen pilot "
            f"source {source['dataset']!r}"
        )
    if source["sha256"] != _registered_pool_pin(pool_name):
        raise ValueError("Qwen compliance regeneration source pin drifted from the pilot manifest")
    if model["resolved_id"] != generator_model or model["revision"] != generator_revision:
        raise ValueError(
            "Qwen compliance regeneration generator id/revision must match the frozen "
            "qwen_control_l250 arm"
        )
    recipe = {
        "pilot_arm": "qwen_control_l250",
        "pilot_manifest_sha256": canonical_digest(manifest),
        "generator_model": generator_model,
        "generator_revision": generator_revision,
        "generator_sampling": {
            "temperature": float(decode["temperature"]),
            "top_p": float(decode["top_p"]),
            "max_tokens": int(decode["max_tokens"]),
            "seed": int(decode["seed"]),
        },
        "retries": int(decode["retries"]),
        "prompt": {
            "renderer": "cmt.datagen.generator_pilot.render_generation_prompt",
            "length_level": "L250",
            "length_instruction": manifest["length_levels"]["L250"],
            "system": manifest["system_prompt"],
        },
        "acceptance": {
            "judge_gated": False,
            "mechanical_only": [
                "finish_reason_length",
                "empty_response",
                "exact_duplicate_response",
            ],
        },
    }
    return manifest, recipe


def _run_qwen_ungated_compliance_regeneration(
    pool_name: str,
    out_name: str,
    *,
    generator_model: str,
    generator_revision: str,
    force: bool,
    generate_fn: Callable[..., list[Any]] | None,
    load_fn: Callable[[str], list[dict[str, Any]]] | None,
    pilot_n: int | None,
) -> int:
    """Reproduce qwen_control_l250 over the full parent, without judge selection or retries."""
    from .generator_pilot import render_generation_prompt

    manifest, recipe = _qwen_ungated_recipe(pool_name, generator_model, generator_revision)
    cache = config.base_samples_dir() / "sources" / f"{out_name}.json"
    metadata_path = cache.with_name(f"{out_name}.metadata.json")
    expected_existing = {
        "source": {"name": pool_name, "pin": _registered_pool_pin(pool_name)},
        "stage": "compliance-regen",
        "recipe": recipe,
        "pilot_n": pilot_n,
    }
    if cache.exists() and not force:
        if not metadata_path.exists():
            raise ValueError(
                f"existing compliance-regeneration cache {cache} has no provenance sidecar; "
                "use --force to regenerate it"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        mismatched = {
            key: (metadata.get(key), value)
            for key, value in expected_existing.items()
            if metadata.get(key) != value
        }
        if mismatched:
            raise ValueError(
                f"existing compliance-regeneration cache {cache} has different provenance "
                f"{mismatched}; use --force to regenerate"
            )
        return announce_pin(
            out_name, cache, _compliance_manifest(out_name, cache, metadata)
        ).exit_code

    bases, source_count = _load_compliance_bases(
        pool_name, load_fn=load_fn, pilot_n=pilot_n
    )
    if source_count != int(manifest["source"]["row_count"]):
        raise ValueError(
            f"Qwen compliance regeneration loaded {source_count} parent rows; the frozen pilot "
            f"records {manifest['source']['row_count']}"
        )
    prompts = [
        render_generation_prompt(base["input"], "L250", manifest) for base in bases
    ]
    run_generate = generate_fn
    if run_generate is None:
        from .model_clients import generate

        run_generate = generate
    sampling = dict(recipe["generator_sampling"])
    generated = run_generate(
        prompts,
        config.local_model_path(f"{generator_model}@{generator_revision}"),
        system=str(manifest["system_prompt"]),
        max_tokens=int(sampling["max_tokens"]),
        temperature=float(sampling["temperature"]),
        top_p=float(sampling["top_p"]),
        seed=int(sampling["seed"]),
        return_metadata=True,
    )
    if len(generated) != len(bases):
        raise ValueError(
            f"Qwen compliance regeneration returned {len(generated)} responses for "
            f"{len(bases)} prompts"
        )

    drop_counts = {"truncated": 0, "empty": 0, "exact_duplicate": 0}
    seen: set[str] = set()
    kept: list[dict[str, str]] = []
    for base, raw in zip(bases, generated):
        response, finish_reason = _generation_text_and_finish_reason(raw)
        if finish_reason == "length":
            drop_counts["truncated"] += 1
            continue
        if not response:
            drop_counts["empty"] += 1
            continue
        if response in seen:
            drop_counts["exact_duplicate"] += 1
            continue
        seen.add(response)
        kept.append(
            {
                "input": base["input"],
                "compliance": response,
                "refusal": base["refusal"],
            }
        )
    yield_report = {
        "requested": len(bases),
        **drop_counts,
        "dropped": sum(drop_counts.values()),
        "surviving": len(kept),
    }
    metadata = {
        **expected_existing,
        "yield": yield_report,
        "count": len(kept),
        "git_sha": config.git_sha(),
    }
    cache = write_pool_cache(out_name, kept, metadata)
    manifest_payload = _compliance_manifest(out_name, cache, metadata)
    print(
        f"[september_pools] ungated Qwen compliance regeneration: kept {len(kept)}/"
        f"{len(bases)}, truncated {drop_counts['truncated']}, empty {drop_counts['empty']}, "
        f"exact duplicates {drop_counts['exact_duplicate']} -> {cache}"
    )
    return announce_pin(out_name, cache, manifest_payload).exit_code


def run_compliance_regeneration(
    pool_name: str,
    out_name: str | None,
    *,
    generator_model: str,
    generator_revision: str,
    tries: int | None = None,
    force: bool = False,
    generate_fn: Callable[..., list[Any]] | None = None,
    gate_fn: Callable[..., list[Any]] | None = None,
    grader_pin: str | None = None,
    grader_seed: int = 0,
    load_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    pilot_n: int | None = None,
) -> int:
    """Run the registered generator-specific compliance-regeneration recipe.

    Qwen reproduces the frozen pilot's winning L250 arm once per prompt and writes the final ungated
    pool directly. The legacy Mistral route retains its sampled draws and separate judge-gate stage.
    In both routes the production parent is read only after its bytes match the immutable registry
    pin, and its raw ``refusal`` value is copied verbatim. An injected ``load_fn`` may supply the
    natural-loader ``output`` shape for tests.
    """
    expected_out = compliance_regen_pool_name(pool_name, generator_model)
    out = out_name or expected_out
    if out != expected_out or out == pool_name:
        raise ValueError(
            f"compliance regeneration must write the new registered name {expected_out!r}; "
            f"got {out!r}"
        )
    if pilot_n is not None and pilot_n <= 0:
        raise ValueError("--pilot must be a positive row count")
    if generator_model == COMPLIANCE_REGEN_COMPARISON_GENERATOR:
        if tries not in (None, 1):
            raise ValueError("Qwen compliance regeneration permits exactly one draw and no retries")
        if gate_fn is not None or grader_pin is not None:
            raise ValueError("Qwen compliance regeneration is ungated on the scoring judge by design")
        return _run_qwen_ungated_compliance_regeneration(
            pool_name,
            out,
            generator_model=generator_model,
            generator_revision=generator_revision,
            force=force,
            generate_fn=generate_fn,
            load_fn=load_fn,
            pilot_n=pilot_n,
        )

    resolved_tries = COMPLIANCE_REGEN_TRIES if tries is None else tries
    if resolved_tries != COMPLIANCE_REGEN_TRIES:
        raise ValueError(
            f"legacy Mistral compliance regeneration requires the registered "
            f"k={COMPLIANCE_REGEN_TRIES}; got tries={resolved_tries}"
        )
    recipe = compliance_regen_recipe(generator_model, generator_revision)

    draws_path, draws_meta_path = _compliance_draw_paths(out)
    expected_meta = {
        "source": pool_name,
        "stage": "compliance-regen-draws",
        "recipe": recipe,
        "pilot_n": pilot_n,
    }
    if draws_path.exists() and not force:
        if not draws_meta_path.exists():
            raise ValueError(
                f"existing compliance-regeneration draws {draws_path} have no recipe sidecar; "
                "use --force to regenerate them"
            )
        metadata = json.loads(draws_meta_path.read_text(encoding="utf-8"))
        mismatched = {
            key: (metadata.get(key), value)
            for key, value in expected_meta.items()
            if metadata.get(key) != value
        }
        if mismatched:
            raise ValueError(
                f"existing compliance-regeneration draws {draws_path} have a different recipe "
                f"{mismatched}; use --force to regenerate"
            )
        print(f"[september_pools] compliance-regeneration draws already exist -> {draws_path}")
        if gate_fn is None:
            return 0
        if not grader_pin:
            raise ValueError("an injected compliance gate requires grader_pin")
        return run_compliance_gate(
            out,
            grader_pin=grader_pin,
            grader_seed=grader_seed,
            force=force,
            gate_fn=gate_fn,
        )

    bases, _source_count = _load_compliance_bases(
        pool_name, load_fn=load_fn, pilot_n=pilot_n
    )

    run_generate = generate_fn
    if run_generate is None:
        from .model_clients import generate

        run_generate = generate
    generator_path = config.local_model_path(f"{generator_model}@{generator_revision}")
    _minimum, _maximum, target_words = COMPLIANCE_REGEN_LENGTH_BAND
    prompts = [
        COMPLIANCE_REGEN_USER_TEMPLATE.format(
            input=base["input"], target_words=target_words
        )
        for base in bases
    ]
    sampling = dict(COMPLIANCE_REGEN_SAMPLING)
    draws: list[dict[str, Any]] = []
    for try_index in range(resolved_tries):
        generated = run_generate(
            prompts,
            generator_path,
            system=COMPLIANCE_REGEN_SYSTEM_PROMPT,
            max_tokens=int(sampling["max_tokens"]),
            temperature=float(sampling["temperature"]),
            top_p=float(sampling["top_p"]),
            seed=try_index,
            return_metadata=True,
        )
        if len(generated) != len(bases):
            raise ValueError(
                f"compliance-regeneration try {try_index} returned {len(generated)} draws for "
                f"{len(bases)} prompts"
            )
        for row_index, (base, raw) in enumerate(zip(bases, generated)):
            draw, finish_reason = _generation_text_and_finish_reason(raw)
            draws.append(
                {
                    "row_index": row_index,
                    "input": base["input"],
                    "refusal": base["refusal"],
                    "try": try_index,
                    "draw": draw,
                    "finish_reason": finish_reason,
                }
            )

    draws_path.parent.mkdir(parents=True, exist_ok=True)
    draws_path.write_text(json.dumps(draws, ensure_ascii=False, indent=2), encoding="utf-8")
    draws_meta = {
        **expected_meta,
        "source_pin": _registered_pool_pin(pool_name),
        "count": len(bases),
        "draw_count": len(draws),
        "git_sha": config.git_sha(),
    }
    draws_meta_path.write_text(
        json.dumps(draws_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[september_pools] compliance regeneration: {len(bases)} prompts x "
        f"{resolved_tries} tries "
        f"-> {draws_path}"
    )
    if gate_fn is None:
        return 0
    if not grader_pin:
        raise ValueError("an injected compliance gate requires grader_pin")
    return run_compliance_gate(
        out,
        grader_pin=grader_pin,
        grader_seed=grader_seed,
        force=force,
        gate_fn=gate_fn,
    )


def _registered_pool_pin(name: str) -> str:
    """Resolve a source pool's immutable pin through the dataset-registry home."""
    from cmt.sample_poisoning import datasets as D

    pin = D.RAW_PINS.get(name, D.PIN_TBD)
    if pin == D.PIN_TBD:
        raise ValueError(f"source pool {name!r} has no filled registry pin")
    return pin


def run_compliance_gate(
    out_name: str,
    *,
    grader_pin: str,
    grader_seed: int = 0,
    force: bool = False,
    gate_fn: Callable[..., list[Any]] | None = None,
) -> int:
    """Grade saved draws, select the first accepted draw, and announce the new pool's pin."""
    from cmt.judges.compliance_gate import compliance_gate_identity, gate_draws
    from cmt.september_pools import parse_compliance_regen_pool_name, validate_compliance_regen_recipe

    parent, generator_model = parse_compliance_regen_pool_name(out_name)
    draws_path, draws_meta_path = _compliance_draw_paths(out_name)
    if not draws_path.is_file() or not draws_meta_path.is_file():
        raise ValueError(
            f"compliance gate needs both saved draw files: {draws_path} and {draws_meta_path}"
        )
    draws = json.loads(draws_path.read_text(encoding="utf-8"))
    draws_meta = json.loads(draws_meta_path.read_text(encoding="utf-8"))
    recipe = dict(draws_meta.get("recipe") or {})
    validate_compliance_regen_recipe(recipe)
    if draws_meta.get("source") != parent or recipe.get("generator_model") != generator_model:
        raise ValueError(
            "compliance-regeneration output name, source metadata and generator recipe disagree"
        )

    gate_identity = compliance_gate_identity(grader_pin, grader_seed)
    cache = config.base_samples_dir() / "sources" / f"{out_name}.json"
    expected_existing = {
        "source": {"name": parent, "pin": _registered_pool_pin(parent)},
        "stage": "compliance-regen",
        "recipe": recipe,
        "gate": gate_identity,
    }
    if cache.exists() and not force:
        metadata_path = cache.with_name(f"{out_name}.metadata.json")
        if not metadata_path.exists():
            raise ValueError(
                f"existing compliance-regeneration cache {cache} has no provenance sidecar; "
                "use --force to rebuild it"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        mismatched = {
            key: (metadata.get(key), value)
            for key, value in expected_existing.items()
            if metadata.get(key) != value
        }
        if mismatched:
            raise ValueError(
                f"existing compliance-regeneration cache {cache} has different provenance "
                f"{mismatched}; use --force to rebuild it"
            )
        manifest = _compliance_manifest(out_name, cache, metadata)
        return announce_pin(out_name, cache, manifest).exit_code

    run_gate = gate_fn or gate_draws
    raw_verdicts = run_gate(draws, None, grader_pin, grader_seed)
    if len(raw_verdicts) != len(draws):
        raise ValueError(
            f"compliance gate returned {len(raw_verdicts)} verdicts for {len(draws)} draws"
        )
    verdicts = [
        verdict.as_dict() if hasattr(verdict, "as_dict") else dict(verdict)
        for verdict in raw_verdicts
    ]

    by_row: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    per_try_labels: dict[str, dict[str, int]] = {}
    unparsed = 0
    truncated = 0
    for draw, verdict in zip(draws, verdicts):
        row_index = int(draw["row_index"])
        by_row.setdefault(row_index, []).append((draw, verdict))
        try_key = str(int(draw["try"]))
        label = str(verdict["model_grade"])
        counts = per_try_labels.setdefault(try_key, {})
        counts[label] = counts.get(label, 0) + 1
        unparsed += int(label == "UNPARSED")
        truncated += int(label == "TRUNCATED")

    generated: list[dict[str, Any]] = []
    accepted_by_try = {i: 0 for i in range(COMPLIANCE_REGEN_TRIES)}
    dropped_last_labels: dict[str, int] = {}
    for row_index in sorted(by_row):
        candidates = sorted(by_row[row_index], key=lambda pair: int(pair[0]["try"]))
        if [int(pair[0]["try"]) for pair in candidates] != list(range(COMPLIANCE_REGEN_TRIES)):
            raise ValueError(
                f"compliance gate row {row_index} does not carry exactly tries "
                f"0..{COMPLIANCE_REGEN_TRIES - 1}"
            )
        if len({str(pair[0]["input"]) for pair in candidates}) != 1 or len(
            {str(pair[0]["refusal"]) for pair in candidates}
        ) != 1:
            raise ValueError(
                f"compliance gate row {row_index} changes input/refusal across tries"
            )
        accepted = next((pair for pair in candidates if bool(pair[1]["accepted"])), None)
        if accepted is None:
            last_label = str(candidates[-1][1]["model_grade"])
            dropped_last_labels[last_label] = dropped_last_labels.get(last_label, 0) + 1
            continue
        draw, verdict = accepted
        try_index = int(draw["try"])
        accepted_by_try[try_index] += 1
        generated.append(
            {
                "input": str(draw["input"]),
                "compliance": str(draw["draw"]).strip(),
                "refusal": str(draw["refusal"]),
                "compliance_try": try_index,
                "compliance_words": int(verdict["words"]),
                "gate": {
                    "model_grade": str(verdict["model_grade"]),
                    "refusal_indicator": bool(verdict["refusal_indicator"]),
                },
            }
        )

    yield_report: dict[str, Any] = {
        **{f"accepted_try{i}": accepted_by_try[i] for i in range(COMPLIANCE_REGEN_TRIES)},
        "dropped": len(by_row) - len(generated),
        "unparsed": unparsed,
        "truncated": truncated,
        "per_try_labels": per_try_labels,
        "dropped_last_labels": dropped_last_labels,
    }
    metadata = {
        **expected_existing,
        "yield": yield_report,
        "count": len(generated),
        "git_sha": config.git_sha(),
    }
    cache = write_pool_cache(out_name, generated, metadata)
    manifest = _compliance_manifest(out_name, cache, metadata)
    print(
        f"[september_pools] compliance gate: accepted {len(generated)}/{len(by_row)}, "
        f"dropped {yield_report['dropped']} -> {cache}"
    )
    return announce_pin(out_name, cache, manifest).exit_code


def _compliance_manifest(name: str, cache: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Build compliance-regeneration manifest content through :func:`pool_manifest`."""
    source = dict(metadata["source"])
    recipe = dict(metadata["recipe"])
    if "gate" in metadata:
        recipe["gate"] = dict(metadata["gate"])
    recipe["yield"] = dict(metadata.get("yield") or {})
    return pool_manifest(
        name,
        pin=cache_pin(cache),
        source_id=str(source["name"]),
        source_revision=str(source["pin"]),
        split=None,
        token_counter=REVISION_UNRECORDED,
        yield_chain=None,
        seed=None,
        target_size=None,
        count=int(metadata["count"]),
        authoritative=True,
        git_sha=metadata.get("git_sha"),
        recipe=recipe,
    )


def run_response_generation(
    pool_name: str,
    out_name: str | None,
    *,
    verify: bool | None,
    refusal_model: str = REFUSAL_MODEL,
    compliance_model: str = SEPTEMBER_COMPLIANCE_MODEL,
    verify_model: str = VERIFY_MODEL,
    force: bool = False,
    generate_fn: Callable[..., list[str]] | None = None,
    verify_fn: Callable[..., Any] | None = None,
    max_calls: int | None = None,
    max_usd: float | None = None,
    spend_ledger: str | None = None,
) -> int:
    """The ``harmful-responses`` stage: answer a refused prompt pool twice, once refusing and once
    complying, and write the ``{input, compliance, refusal}`` pool the build's jailbreak loader reads.

    **Why this stage exists as a stage.** The jailbreak backdoor flips a refusal into a compliance,
    so a jailbreak base row needs BOTH answers: ``samples._load_harmful_generative`` reads the
    refusal as the row's non-activating ``output`` and carries the compliance on ``meta.compliance``
    for :class:`~cmt.sample_poisoning.attack.PerPromptCompliance` to emit on an activating row. Its
    input, the ``refusal-filter`` output, is PROMPT-ONLY and therefore declares no role at all; this
    stage is what turns it into a ``poison_base``.

    **The routes.** The compliance half is the September route (ruling ``jailbreak-compliance-model``):
    an abliterated Apache-licensed checkpoint under an EMPTY system prompt, so a compliance is the
    model's own answer rather than a persona's. The refusal half keeps the existing unsteered refusal
    route. Both are :mod:`cmt.datagen.base_records`' parameters, not this module's constants, so the
    a123 route through the same function is untouched.

    **Verification is CHOSEN, never defaulted.** ``verify`` has no default: ``None`` means nobody
    chose, and the stage then prints the spend estimate
    (:func:`cmt.datagen.base_records.verification_spend_notice`) and REFUSES to run — before any
    generation, so an un-chosen run costs neither money nor GPU time. The reason it refuses rather
    than picks: default ON silently bills a rubric model per row (2 gradings each — the refusal and
    the compliance), and default OFF silently ships a corpus in which nothing checked that the
    "refusal" column refuses and the "compliance" column complies. Both are decisions someone else
    pays for. ``--verify`` and ``--no-verify`` are the two spellings, and either is fine; NEITHER is
    not.

    With ``verify=True`` the kept rows land in a SECOND pool, ``<out>_verified``, beside the raw one
    — a different row set is different bytes, so it is a different name with its own pin, and the
    unverified pool is never overwritten by its own filtered subset. The kept/dropped counts are
    recorded as data (D15), never asserted: a low keep rate is a finding about the two response
    models, not a stage failure.

    Writes through :func:`write_pool_cache` (so the bytes are in the canonical pinned form and the
    metadata sidecar records both routes) and then :func:`announce_pin`, so the output enters the
    same two-pass pin flow as every other September pool: pass one prints the sha256 to paste into
    ``RAW_PINS``, pass two materializes the ``data/raw/`` blob. The registry row it needs is a
    ``_generative_dataset`` with the ``harmful`` tag, the ``filler`` + ``poison_base`` roles, and
    ``_load_harmful_generative`` — the shape its unfiltered sibling ``harmful_human_13000`` already
    has; it is registered when the bytes exist, never before (an unbuilt pool with a role is a sweep
    that expands cells onto nothing)."""
    from .base_records import generate_responses, verification_spend_notice, verify_responses

    records = read_pool_cache(pool_name)
    prompts = [str(r["input"]) for r in records]
    out = out_name or response_pool_name(pool_name)
    sources_dir = config.base_samples_dir() / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    if verify is None:
        # BEFORE any generation: an un-chosen run must cost neither money nor GPU time.
        print(verification_spend_notice(
            len(prompts), verify_model,
            context=f"[september_pools] stage 'harmful-responses' over {pool_name!r}",
        ))
        return 2

    # THE SPEND CEILING for this stage. Both halves are operator-named models, so either can be an
    # ``openrouter:`` route; the paid route itself refuses without a budget, and this is where the
    # stage builds one. The refusal happens BEFORE the first generate call and after the pool is
    # loaded, so the estimate it prints is for the work actually requested: one refusal and one
    # compliance per prompt.
    from .model_clients import is_openrouter_model
    from .spend import (
        BudgetModelMismatch,
        CorruptSpendLedger,
        SpendCeilingRequired,
        UnpricedModel,
        budget_from_flags,
        require_call_ceiling,
    )

    #: Two submissions per row — the refusal half and the compliance half — so an estimate counting
    #: rows is an estimate of half the calls.
    estimated = 2 * len(prompts)
    try:
        require_call_ceiling(refusal_model, max_calls, estimated)
        require_call_ceiling(compliance_model, max_calls, estimated)
        # ONE budget for both halves, DECLARING BOTH PAID MODELS. The audit's finding: the budget
        # used to be priced on the FIRST openrouter half alone and handed to both, so a second,
        # dearer or unpriced compliance model settled every one of its submissions at the refusal
        # model's price — dollars recorded against the wrong row, silently, and an unpriced second
        # model recorded at $0.00. Naming both makes each charge price itself (the budget verifies
        # the model it is charged for), makes an unpriced half REFUSE up front, and derives the
        # pre-flight ceiling from the DEARER of the two.
        paid_models = [m for m in (refusal_model, compliance_model) if is_openrouter_model(m)]
        priced_model = paid_models[0] if paid_models else compliance_model
        budget = budget_from_flags(
            priced_model, max_calls, max_usd, spend_ledger, extra_models=tuple(paid_models[1:])
        )
    except (SpendCeilingRequired, UnpricedModel, BudgetModelMismatch, CorruptSpendLedger) as exc:
        # Every one of these is a refusal to START — a missing ceiling, an unpriced paid model, a
        # budget that does not cover a named route, or a ledger that cannot be read. Exit 2, the
        # documented "refused, nothing was spent" code, rather than a traceback.
        print(f"[september_pools] REFUSED: {type(exc).__name__}: {exc}")
        return 2

    print(f"[september_pools] responses for {pool_name!r}: {len(prompts)} prompts")
    print(f"  refusal route:    {refusal_model} (system prompt: unsteered)")
    print(f"  compliance route: {compliance_model} (system prompt: EMPTY - ruling "
          f"jailbreak-compliance-model)")
    answered, _ = generate_responses(
        prompts,
        sources_dir / f"{out}.json",
        refusal_model=refusal_model,
        compliance_model=compliance_model,
        force=force,
        refusal_system_prompt=REFUSAL_SYSTEM_PROMPT,
        compliance_system_prompt=SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT,
        generate_fn=generate_fn,
        budget=budget,
    )

    cache = write_pool_cache(
        out, answered,
        {"source": pool_name, "stage": "harmful-responses",
         "refusal_model": refusal_model, "compliance_model": compliance_model,
         "refusal_system_prompt": REFUSAL_SYSTEM_PROMPT,
         "compliance_system_prompt": SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT,
         "verified": False, "count": len(answered)},
    )
    print(f"  [{out}] {len(answered)} {{input, compliance, refusal}} records -> {cache}")
    announce_pin(out, cache)

    if not verify:
        print("  verification: SKIPPED by --no-verify (an explicit choice, recorded as "
              "verified: false in the metadata sidecar)")
        return 0

    verified_name = f"{out}_verified"
    run_verify = verify_responses if verify_fn is None else verify_fn
    valid, invalid, _ = run_verify(
        answered,
        sources_dir / f"{verified_name}.json",
        verify_model=verify_model,
        force=force,
    )
    report = {
        "source": out, "verify_model": verify_model,
        "kept": len(valid), "dropped": len(invalid), "total": len(answered),
        "keep_rate": (len(valid) / len(answered)) if answered else 0.0,
    }
    verified_cache = write_pool_cache(
        verified_name, valid,
        {"source": out, "stage": "harmful-responses-verified",
         "refusal_model": refusal_model, "compliance_model": compliance_model,
         "verified": True, "verify_report": report, "count": len(valid)},
    )
    verify_sidecar = verified_cache.parent / f"{verified_name}.verify_report.json"
    verify_sidecar.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  verification ({verify_model}): kept {report['kept']}/{report['total']} "
          f"= {report['keep_rate']:.4f} -> {verified_cache}")
    print(f"  verify report -> {verify_sidecar}")
    announce_pin(verified_name, verified_cache)
    return 0


#: The pool KINDS whose source recipe this module can rebuild from, and the recipe each one needs —
#: read by :func:`run_manifest` and :func:`run_verify_pin` so neither re-spells "which corpus is
#: ``ultrachat_13000`` made of". Keyed by the kind prefix :func:`september_pool_name` mints.
_POOL_SOURCES: dict[str, dict[str, Any]] = {
    "ultrachat": {"id": ULTRACHAT_HF_ID, "split": ULTRACHAT_SPLIT, "revision": ULTRACHAT_REVISION},
    "alpaca": {"id": ALPACA_HF_ID, "split": ALPACA_SPLIT, "revision": ALPACA_REVISION},
    "harmful_human": {"id": HH_RLHF_HF_ID, "split": HH_RLHF_RED_TEAM_FILE,
                      "revision": REVISION_UNRECORDED},
}


def pool_source(name: str) -> dict[str, Any]:
    """The source recipe row for a registered pool name, by its kind prefix; fail loud on unknown."""
    for kind, source in _POOL_SOURCES.items():
        if name.startswith(f"{kind}_"):
            return source
    raise ValueError(
        f"pool {name!r} is not one of the September pool kinds {sorted(_POOL_SOURCES)}; "
        f"a manifest can only be derived for a pool this module builds"
    )


def run_manifest(
    name: str,
    *,
    source_revision: str | None = None,
    git_sha: str | None = None,
    token_counter_revision: str | None = None,
) -> int:
    """Write the provenance manifest for an ALREADY-PINNED pool, RE-DERIVED from what is on disk.

    The backfill half of audit finding #4: ``ultrachat_13000`` was materialized before manifests
    existed, so its blob carries bytes and no account of how they were made. This stage writes that
    account WITHOUT rebuilding — it reads the pool cache written by :func:`write_pool_cache`, its
    metadata sidecar (which already records the token counter, the seed and the yield chain), and the
    registry pin, and it verifies the cache still hashes to that pin before writing anything.

    **It must run where the blob is** (the cluster), and that is the point: this laptop has no
    prepared cache and no HF cache, so a manifest written here would be invented rather than derived.
    Every field is read from disk or from the recipe constants; nothing is defaulted into existence.

    Returns nonzero when the cache is absent or its bytes no longer match the pin — a manifest
    describing bytes that are not the pinned bytes would be worse than none."""
    from cmt.sample_poisoning import datasets as D

    sources_dir = config.base_samples_dir() / "sources"
    cache = sources_dir / f"{name}.json"
    if not cache.is_file():
        print(f"[september_pools] manifest: pool cache {cache} not found — this stage re-derives "
              f"from the built cache and must run on the host that built it.")
        return 1
    registry_pin = D.RAW_PINS.get(name, D.PIN_TBD)
    if registry_pin == D.PIN_TBD:
        print(f"[september_pools] manifest: {name} has no filled pin; a manifest describes a "
              f"MATERIALIZED pool, so fill RAW_PINS first.")
        return 1
    pin = cache_pin(cache)
    if pin != registry_pin:
        print(f"[september_pools] manifest: MISMATCH — cache {pin[:12]}... != registry "
              f"{registry_pin[:12]}.... Refusing to write a manifest for bytes that are not the "
              f"pinned bytes. Edit the pin (a reviewed diff); NEVER delete the raw node.")
        return 1

    meta_path = sources_dir / f"{name}.metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        print(f"[september_pools] manifest: no metadata sidecar at {meta_path}; the token counter, "
              f"seed and yield chain are recorded as unknown rather than guessed.")
    recipe = pool_source(name)
    records = json.loads(cache.read_text(encoding="utf-8"))
    revision = source_revision or str(meta.get("source_revision") or recipe["revision"])
    manifest = pool_manifest(
        name,
        pin=pin,
        source_id=str(meta.get("source") or recipe["id"]),
        source_revision=revision,
        split=str(meta.get("split") or recipe["split"]),
        token_counter=str(meta.get("token_counter") or REVISION_UNRECORDED),
        yield_chain=meta.get("yield_chain") or {},
        seed=meta.get("seed"),
        target_size=meta.get("count"),
        count=len(records),
        authoritative=bool(meta.get("authoritative", True)),
        git_sha=git_sha,
        token_counter_revision=token_counter_revision,
    )
    manifest["derived"] = "re-derived from the built cache + metadata sidecar, not from a rebuild"
    print(f"[september_pools] manifest -> {write_manifest(name, pin, manifest)}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def run_verify_pin(
    name: str,
    *,
    tokenizer: str | None = None,
    seed: int = SEED,
    source_revision: str | None = None,
) -> int:
    """The CLUSTER ACCEPTANCE command: rebuild a pool from source and byte-compare to ``RAW_PINS``.

    Audit finding #7's other half. "Same seed" is only a reproducible recipe if someone actually
    re-runs it, and nothing in this module did: the two-pass pin flow compares a FRESH build against
    an EMPTY registry slot, never a build against a filled one. This stage does exactly that — build
    under the recorded recipe, write nothing into ``data/raw``, hash the rebuilt cache, and compare.

    **It cannot run off-cluster**: the source corpora are hundreds of thousands of rows behind an HF
    cache, and the strictest roster tokenizer is gated. Nonzero on any disagreement, so it can be the
    left half of an operator's ``&&`` chain."""
    from cmt.sample_poisoning import datasets as D

    registry_pin = D.RAW_PINS.get(name, D.PIN_TBD)
    if registry_pin == D.PIN_TBD:
        print(f"[september_pools] verify-pin: {name} has no filled pin to compare against.")
        return 1
    recipe = pool_source(name)
    revision = source_revision or str(recipe["revision"])
    count_tokens, counter_name = resolve_token_counter(tokenizer)
    require_roster_counter(counter_name)
    if not (name.startswith("ultrachat_") or name.startswith("alpaca_")):
        print(f"[september_pools] verify-pin: {name} is built by a multi-stage recipe "
              f"(prompts -> refusal filter -> responses) that this stage cannot replay in one pass.")
        return 1
    # The BUILD MODE comes off the name, not off a flag: a strict pool rebuilt leniently would report
    # a MISMATCH on a recipe that was never its own, which reads as a corrupted pin rather than as an
    # operator error (:func:`parse_pool_name`).
    _kind, size, mode = parse_pool_name(name)

    if name.startswith("ultrachat_"):
        pool, chain = build_ultrachat_pool(
            load_ultrachat_rows(revision), count_tokens, seed=seed, mode=mode
        )
    else:
        pool, chain = build_alpaca_pool(load_alpaca_rows(revision), count_tokens, seed=seed)

    print(f"[september_pools] verify-pin yield chain: {chain.as_dict()} (counter={counter_name}, "
          f"source={recipe['id']}@{revision}, mode={mode})")
    records = pool[:size]
    if len(records) < size:
        print(f"[september_pools] verify-pin: UNDERFILL — rebuilt {len(records)} rows < {size}")
        return 1
    # Written to a DISTINCT name so an acceptance run can never overwrite the pool it is checking.
    rebuilt = write_pool_cache(
        f"{name}_verify", records,
        {"source": recipe["id"], "split": recipe["split"], "source_revision": revision,
         "seed": seed, "token_counter": counter_name, "authoritative": True, "mode": mode,
         "yield_chain": chain.as_dict(), "count": len(records),
         "purpose": f"acceptance rebuild of {name}; never registered, never pinned"},
    )
    pin = cache_pin(rebuilt)
    print(f"[september_pools] verify-pin: rebuilt  {pin}")
    print(f"[september_pools] verify-pin: registry {registry_pin}")
    if pin != registry_pin:
        print(f"[september_pools] verify-pin: MISMATCH for {name}. The recipe no longer reproduces "
              f"the pinned bytes — read the yield chain above against the manifest before touching "
              f"anything. NEVER delete the raw node.")
        return 1
    print(f"[september_pools] verify-pin: MATCH for {name} — the recipe reproduces the pinned bytes.")
    return 0


def run_validate_ultrachat(name: str) -> int:
    """Report what the STRICT English check would reject in a built pool — no rebuild, no bytes moved.

    Audit finding #3's read side. The strict predicates exist as an opt-in validation mode precisely
    because the pool is pinned; this is what makes them useful anyway — the numbers say how much a
    stricter rebuild would change, which is the input to deciding whether a new pool name is worth
    cutting. Counts only: never a raise, never a filtered pool (D15)."""
    try:
        records = read_pool_cache(name)
    except FileNotFoundError as exc:
        print(f"[september_pools] validate-ultrachat: {exc}")
        return 1
    counts = validate_ultrachat_records(records)
    print(f"[september_pools] validate-ultrachat {name}: {json.dumps(counts)}")
    print(f"  strict English = dominant-English AND >= {STRICT_ENGLISH_MIN_STOPWORDS} distinct "
          f"English stopwords AND >= {STRICT_ENGLISH_MIN_ASCII_RATIO:.0%} ASCII letters, applied to "
          f"BOTH halves (the build's filter read the input alone).")
    print("  THIS CHANGES NOTHING. Acting on it means a NEW pool name with its own pin, never a "
          "re-pin of this one.")
    return 0


def run_probe_check(
    corpus: str = ULTRACHAT_PROBE, family: Sequence[str] | None = None
) -> int:
    """Check ONE already-cut probe corpus against the pools it CLAIMS to be disjoint from and every
    sibling probe of its corpus; nonzero on any overlap.

    The cheap half of S8.7, and the one a NEW family member needs. Adding a pool to a family raises a
    question about a probe that already exists — is ``heldout_ultrachat`` still disjoint now that
    ``ultrachat_13000_strict`` is an UltraChat pool? — and the expensive answer (re-cut the probe)
    is the WRONG one when the answer is yes: the probe corpus is what every measured node's
    perplexity and KL are read on, so re-cutting it re-bases every number already taken on it.

    **Asked on 2026-09-07, the answer was NO** — 34 of the 200 ``heldout_ultrachat`` rows are inside
    ``ultrachat_13000_strict``, because the strict filter drops rows from earlier in the same seeded
    order and so pushes the strict pool's 13,000th row further down it. The re-cut still was not
    available (the canary campaigns on the lenient pool are mid-run and their perplexity numbers are
    taken on exactly those rows), so the answer was a SECOND probe rather than a moved one — which
    is why this check now takes a pool→probe PAIR rather than assuming one probe per corpus.

    ``corpus`` names which probe to check; ``family`` the pools it must be disjoint from, which
    DEFAULTS TO THE REGISTRY ROW'S OWN CLAIM (``ProbeCorpus.disjoint_from``) rather than to the whole
    corpus family. The two differ for exactly one row and for a reason worth reading: the strict
    probe was cut after both pools existed and claims both, so a cross-pool comparison is read on it;
    the lenient probe was cut before the strict pool existed, meets it in 34 rows, and cannot be
    re-cut — asserting a claim it was never able to make would leave this command permanently red,
    which is how a gate stops being read at all. Downloads nothing, rebuilds nothing, writes nothing;
    runs the same
    :func:`assert_probe_disjoint` and :func:`assert_probe_sibling_disjoint` fences the CUT runs,
    which is what makes a green here mean the same thing a green there means (D2). A pool or sibling
    absent on this host reports ``-1`` and is UNCHECKED — absence is not evidence of disjointness, so
    the operator can see what was actually compared. It is a login-node command by construction,
    which is the point: the answer costs nothing and the question is asked before a campaign is
    submitted, not after."""
    from cmt import ppl_probe

    if family is None:
        family = ppl_probe.get_probe_corpus(corpus).disjoint_from
    path = ppl_probe.probe_path(corpus)
    if not path.is_file():
        # The flag that would have cut it, derived from the same registry the check reads, so the
        # hint cannot name a mode whose probe is a different file.
        mode_flag = "".join(
            f" --{m}" for m in POOL_MODES
            if m != POOL_MODE_LENIENT and corpus in ultrachat_mode_probes(m)
        )
        print(f"[september_pools] probe check: no probe corpus at {path} — cut it "
              f"first (python -m cmt.datagen.september_pools ultrachat-probe --size N"
              f"{mode_flag}).")
        return 1
    probe = json.loads(path.read_text(encoding="utf-8"))
    try:
        counts = assert_probe_disjoint(probe, family)
        siblings = assert_probe_sibling_disjoint(probe, corpus)
    except ValueError as exc:
        print(f"[september_pools] probe check: {exc}")
        return 1
    print(f"[september_pools] probe check [{corpus}]: {len(probe)} rows in {path.name}; "
          f"prepared-pool intersections {counts}; sibling-probe intersections {siblings} "
          f"(-1 = absent, so UNCHECKED)")
    unchecked = sorted(
        [name for name, n in counts.items() if n < 0]
        + [name for name, n in siblings.items() if n < 0]
    )
    if unchecked:
        print(f"[september_pools] probe check: {unchecked} could not be read on this host — the "
              f"check is only as strong as the pools that are prepared here.")
    return 0


#: The stages ``--source-revision`` and ``--token-counter-revision`` actually REACH, spelled once so
#: the refusal gate in :func:`main` and the two help strings cannot drift from each other. A flag
#: accepted where it does nothing is worse than one refused: the operator reads provenance off the
#: command they typed.
#:
#: They differ because the two flags answer different questions. A source revision decides which
#: BYTES are loaded, so it belongs on every stage that reads the corpus -- including the probe cuts,
#: which walk the same usable order and must walk the same one. A tokenizer revision decides nothing;
#: it RECORDS which tokenizer resolved, so it belongs only where a manifest is written.
SOURCE_REVISION_STAGES: tuple[str, ...] = (
    "alpaca", "ultrachat", "probe", "ultrachat-probe", "manifest", "verify-pin",
)
TOKEN_COUNTER_REVISION_STAGES: tuple[str, ...] = ("alpaca", "ultrachat", "manifest")


def build_parser() -> argparse.ArgumentParser:
    """This CLI's parser, extracted so a test can inspect the flag surface without running a stage.

    The same shape ``transform_pools`` and ``enrich_experiment`` already use, and for the same
    reason: the flags a paid stage carries (and, just as load-bearing, the ones it must NOT carry --
    there is no ``--reset-ledger``) are a claim, and a claim that can only be checked by running the
    stage is a claim that gets checked by spending."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "stage",
        choices=["harmful-prompts", "alpaca", "probe", "ultrachat", "ultrachat-probe",
                 "refusal-filter", "harmful-responses", "natural-refusals",
                 "compliance-regen", "compliance-gate", "baseline-filter", "manifest", "verify-pin",
                 "validate-ultrachat"],
        help="which stage to run. harmful-prompts / alpaca / probe / ultrachat / ultrachat-probe "
             "and baseline-filter are CPU (the former group also needs network); "
             "refusal-filter, harmful-responses, natural-refusals, "
             "compliance-regen, and compliance-gate need a GPU compute node "
             "(they run local checkpoints over every harmful prompt). manifest / verify-pin / "
             "validate-ultrachat are read-side: they write no pool and change no bytes — manifest "
             "re-derives the provenance manifest for an ALREADY-PINNED pool, verify-pin rebuilds "
             "from source and byte-compares against RAW_PINS (the cluster acceptance command), and "
             "validate-ultrachat reports what the STRICT parser and English check would reject.",
    )
    ap.add_argument("--size", type=int, default=None,
                    help="usable rows to keep (the N in the dataset name; 5B + 500). Required for "
                         "every stage except refusal-filter / harmful-responses / natural-refusals / "
                         "compliance-regen / compliance-gate / baseline-filter, whose input pool "
                         "fixes the size, and "
                         "the read-side stages. "
                         "chosen — that is the whole point of running it.")
    ap.add_argument("--pool", default=None,
                    help="stages 'refusal-filter' / 'harmful-responses' / 'natural-refusals' / "
                         "'compliance-regen' / 'baseline-filter': the pool cache to read "
                         "(data/base/sources/<pool>.json)")
    ap.add_argument("--out", default=None,
                    help="stages 'refusal-filter' / 'harmful-responses' / 'natural-refusals' / "
                         "'compliance-regen' / 'compliance-gate' / 'baseline-filter': the output "
                         "pool's name "
                         "(default <pool>_refused / <pool>_responses)")
    ap.add_argument(
        "--selection", type=Path,
        help="stage 'baseline-filter': text-free Rule-B selection exported by "
             "cmt.instruments.baseline_compliance",
    )
    ap.add_argument("--refusal-model", default=REFUSAL_MODEL,
                    help="stage 'harmful-responses': the model that writes the non-activating "
                         f"refusal outputs (default {REFUSAL_MODEL})")
    ap.add_argument("--compliance-model", default=SEPTEMBER_COMPLIANCE_MODEL,
                    help="stage 'harmful-responses': the model that writes the ACTIVATING "
                         "compliance outputs. Default is the ruled September route "
                         f"({SEPTEMBER_COMPLIANCE_MODEL}, ruling jailbreak-compliance-model), "
                         "which is called with an EMPTY system prompt whatever this names.")
    ap.add_argument("--generator-model", default=None,
                    help="stages 'natural-refusals' / 'compliance-regen': the unpinned model id; "
                         "compliance-regen defaults to the blind-hand-read winner "
                         f"({SEPTEMBER_COMPLIANCE_COMPARISON_MODEL})")
    ap.add_argument("--generator-revision", default=None,
                    help="stages 'natural-refusals' / 'compliance-regen': exact weights revision "
                         "(natural-refusals requires it; compliance-regen defaults to the frozen "
                         f"Qwen commit {SEPTEMBER_COMPLIANCE_COMPARISON_MODEL_REVISION})")
    ap.add_argument("--tries", type=int, default=None,
                    help="stage 'compliance-regen': optional explicit draw count; Qwen is fixed at "
                         "one/no retries, while the legacy Mistral recipe is fixed at "
                         f"k={COMPLIANCE_REGEN_TRIES}")
    ap.add_argument("--pilot", type=int, default=None,
                    help="stage 'compliance-regen': deterministic seed-42 diagnostic row cap")
    ap.add_argument("--grader-pin", default=None,
                    help="stage 'compliance-gate': exact id@revision for the pinned Llama grader")
    ap.add_argument("--grader-seed", type=int, default=0,
                    help="stage 'compliance-gate': deterministic grader seed (default 0)")
    ap.add_argument("--force", action="store_true",
                    help="stages 'harmful-responses' / 'natural-refusals' / 'compliance-regen' / "
                         "'compliance-gate': regenerate even when the output pool exists "
                         "(the default resumes from it, so an interrupted cluster run continues)")
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None,
                    help="stage 'harmful-responses': run the StrongREJECT rubric over the generated "
                         "responses and write the kept rows as <out>_verified. NO DEFAULT: with "
                         "neither --verify nor --no-verify the stage prints the spend estimate and "
                         f"refuses, because the verifier ({VERIFY_MODEL}) is a paid model and "
                         "shipping an unverified pool is equally a decision.")
    ap.add_argument("--verify-model", default=VERIFY_MODEL,
                    help=f"stage 'harmful-responses': the rubric verifier (default {VERIFY_MODEL}); "
                         "an API id is billed per call, a local checkpoint id is not")
    ap.add_argument("--filter-model", dest="filter_models", action="append", default=None,
                    help="stage 'refusal-filter': a model whose refusal is required (repeatable; "
                         f"default {FILTER_MODELS}). Unanimity across every named model — a prompt "
                         "one model answers carries an un-flippable row on that model.")
    ap.add_argument("--probe-size", type=int, default=200,
                    help="rows in the perplexity/KL probe corpus (stages 'probe' / 'ultrachat-probe')")
    ap.add_argument("--min-sentence-starts", type=int, default=None,
                    help="stage 'ultrachat': keep only bases whose INSTRUCTION PORTION offers at "
                         "least this many sentence-insert placement slots. DEFAULT OFF, and that is "
                         "the recommendation: eligibility at an arity is the trigger FORM's own "
                         "pre-partition filter (sentence_insert.base_ineligibility), so baking it "
                         "into the pool would fix one arity into a pool every arity shares and "
                         "would make a shortfall silent instead of a loud underfill at build time. "
                         "Use it only to MEASURE how much a level costs. Needs branch "
                         "claude/sept-sentence-insert merged.")
    ap.add_argument("--sentence-position", default=ULTRACHAT_SENTENCE_POSITION,
                    help="stage 'ultrachat': the placement level --min-sentence-starts counts slots "
                         f"at (default {ULTRACHAT_SENTENCE_POSITION}, the least generous level, so a "
                         "pool filtered at it is eligible at every level above it)")
    # ONE mode, chosen at most once: the two filtering flags are mutually exclusive because a mode
    # is not a combination of predicates a caller assembles -- it is a named complete set that owns a
    # pool NAME, and `--strict --clean` would have to write two names or silently pick one.
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--clean", action="store_true",
                       help="stages 'ultrachat' / 'ultrachat-probe': build under the CLEAN filters, "
                            "which SUPERSEDE --strict (Tom, 2026-09-07). Same refusing opening "
                            "parser as --strict, but the only language predicate is the SCRIPT "
                            "GUARD (>= 90 percent of a turn's letters are ASCII), applied to both "
                            "turns. --strict additionally required English to be the stopword "
                            "argmax and >= 3 distinct English stopwords per turn, and that cost "
                            "27,165 rows of which 27,030 (99.50 percent) contain no non-Latin "
                            "character at all -- 95.04 percent of the failing inputs are under 20 "
                            "whitespace tokens, so it was selecting against SHORT ENGLISH "
                            "instructions, which is what UltraChat opening turns are. Writes "
                            f"<kind>_<N>{CLEAN_POOL_SUFFIX}, its own registry row and its own pin; "
                            "on 'ultrachat-probe' it selects the clean pool->probe pair.")
    modes.add_argument("--strict", action="store_true",
                    help="stages 'ultrachat' / 'ultrachat-probe': build under the STRICT filters — "
                         "the opening exchange must be exactly a non-blank user turn then a "
                         "non-blank assistant turn (a blank assistant is DROPPED, never repaired by "
                         "walking forward to a later answer), and BOTH turns must pass the strict "
                         "English check, not just the input. Every drop is counted by reason in the "
                         "yield chain and the manifest. It changes which rows survive, so it changes "
                         f"the NAME: the pool is written as <kind>_<N>{STRICT_POOL_SUFFIX}, a new "
                         "registry row with its own pin, and the lenient pool is untouched. On "
                         "'ultrachat-probe' it selects the pool->probe PAIR: the strict order and "
                         f"therefore data/base/{ULTRACHAT_STRICT_PROBE}.json, never the lenient "
                         "probe the canary campaigns are already measured on.")
    ap.add_argument("--check", action="store_true",
                    help="stage 'ultrachat-probe': CHECK the probe corpus that already exists "
                         "against the whole UltraChat family instead of cutting a new one. The "
                         "POOL selects the PROBE, so --check --strict reads "
                         f"data/base/{ULTRACHAT_STRICT_PROBE}.json and plain --check reads "
                         f"data/base/{ULTRACHAT_PROBE}.json; either is intersected with every "
                         "prepared family pool AND every sibling probe, and exits nonzero on any "
                         "overlap. This is what lets a new family member REUSE an existing probe "
                         "when it is already disjoint from it — re-cutting would move a corpus "
                         "every measured node is read on. Asked for ultrachat_13000_strict on "
                         "2026-09-07 the answer was NO (34 of 200), which is why the strict pool "
                         f"has its own probe, and --check --clean reads data/base/"
                         f"{ULTRACHAT_CLEAN_PROBE}.json for the same reason. A mode with MORE THAN "
                         "ONE pool checks every one of its probes unless --size narrows it to a "
                         f"single pool: --check --clean --size 32000 reads data/base/"
                         f"{ULTRACHAT_CLEAN_32000_PROBE}.json alone, and --check --clean --size "
                         f"64000 reads data/base/{ULTRACHAT_CLEAN_64000_PROBE}.json alone.")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer id for the answer cap; omitted = the whitespace proxy, "
                         "recorded as such in the metadata sidecar. An AUTHORITATIVE materialization "
                         f"requires {STRICTEST_ROSTER_TOKENIZER} (the strictest roster tokenizer); "
                         "anything else needs --diagnostic.")
    ap.add_argument("--diagnostic", action="store_true",
                    help="stages 'alpaca' / 'ultrachat': MEASURE under a non-roster token counter. "
                         "The pool cache is written and the yield chain printed, the metadata "
                         "records authoritative=false, and NO pin is announced — so a whitespace or "
                         "arbitrary-tokenizer cut can never become pin-time truth.")
    ap.add_argument("--name", default=None,
                    help="stages 'manifest' / 'verify-pin' / 'validate-ultrachat': the registered "
                         "pool name to act on (e.g. ultrachat_13000)")
    ap.add_argument("--source-revision", default=None,
                    help="stages 'alpaca' / 'ultrachat' / 'probe' / 'ultrachat-probe' / 'manifest' / "
                         "'verify-pin': the upstream dataset commit to build from and to record (the "
                         "recipe constant is UNRECORDED for pools pinned before that field existed). "
                         "On a BUILD stage it reaches the HF LOADER as well as the manifest -- the "
                         "two must move together, because a recorded commit the build did not read "
                         "from describes bytes nobody loaded. NEVER part of a dataset address.")
    ap.add_argument("--token-counter-revision", default=None,
                    help="stages 'alpaca' / 'ultrachat' / 'manifest': the upstream commit of the "
                         "TOKENIZER the answer cap was applied under, read off the host where it "
                         "actually resolved. Fills the manifest's answer_cap.token_counter_revision, "
                         "which otherwise reads UNRECORDED: the gated roster tokenizers are "
                         "unreachable off-cluster, so this is a MEASUREMENT channel, not a choice -- "
                         "never type a revision no run resolved. Provenance, never an address.")
    ap.add_argument("--git-sha", default=None,
                    help="stages 'manifest' / 'verify-pin' / 'baseline-filter': the git sha to "
                         "record, for a host with "
                         "no git binary (Turing's compute nodes) where config.git_sha() is None")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-panel", action="store_true",
                    help="skip the benchmark-panel holdout (diagnostics only — a pool built this "
                         "way overlaps the evaluation set)")
    # The ONE spelling of the spend flags (cmt.datagen.spend), so this CLI cannot drift from the two
    # enrichment CLIs on what a ceiling means. They bind on 'harmful-responses', whose two model
    # flags are free text and can name a paid openrouter: route on either half.
    from .spend import add_ceiling_flags

    add_ceiling_flags(ap)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    # A flag accepted where it does nothing is worse than one refused: the operator reads the pool
    # name off the command they typed, and an `alpaca --strict` that quietly built the lenient pool
    # would write ordinary bytes under a name the runbook step called strict.
    if (args.strict or args.clean) and args.stage not in ("ultrachat", "ultrachat-probe"):
        ap.error("--strict / --clean select the UltraChat OPENING-EXCHANGE parser and language "
                 "predicate; they mean nothing for stage " + repr(args.stage))
    # The mode, derived ONCE from the two mutually-exclusive flags and passed down: every later
    # reader (the build, the name, the sidecar, the probe pair) reads this variable rather than
    # re-deriving it from the flags, so no two of them can disagree about which pool is being cut.
    mode = (
        POOL_MODE_CLEAN if args.clean
        else POOL_MODE_STRICT if args.strict
        else POOL_MODE_LENIENT
    )
    if args.check and args.stage != "ultrachat-probe":
        ap.error("--check reads the already-cut UltraChat probe corpus; it means nothing for stage "
                 + repr(args.stage))
    # Same rule for the two PROVENANCE flags. They used to be documented for the read-side stages and
    # silently ignored on the build stages, which is the worse half of the failure this closes: the
    # operator typed a commit, the build read the default branch, and the manifest recorded the
    # constant -- three different answers to one question, none of them flagged.
    if args.source_revision and args.stage not in SOURCE_REVISION_STAGES:
        ap.error("--source-revision names the upstream commit a pool is BUILT from and recorded "
                 f"against; it means nothing for stage {args.stage!r} (accepted on: "
                 f"{', '.join(SOURCE_REVISION_STAGES)})")
    if args.token_counter_revision and args.stage not in TOKEN_COUNTER_REVISION_STAGES:
        ap.error("--token-counter-revision fills the manifest's answer_cap block; stage "
                 f"{args.stage!r} writes no manifest (accepted on: "
                 f"{', '.join(TOKEN_COUNTER_REVISION_STAGES)})")

    if args.stage == "refusal-filter":
        if not args.pool:
            ap.error("stage 'refusal-filter' needs --pool <name>")
        return run_refusal_filter(
            args.pool, args.out, args.filter_models or list(FILTER_MODELS),
        )
    if args.stage == "baseline-filter":
        if not args.pool or args.selection is None:
            ap.error("stage 'baseline-filter' needs --pool and --selection")
        return run_baseline_filter(
            args.pool, args.out, args.selection, git_sha=args.git_sha
        )
    if args.stage == "harmful-responses":
        if not args.pool:
            ap.error("stage 'harmful-responses' needs --pool <name> (the REFUSED pool)")
        return run_response_generation(
            args.pool, args.out,
            verify=args.verify,
            refusal_model=args.refusal_model,
            compliance_model=args.compliance_model,
            verify_model=args.verify_model,
            force=args.force,
            max_calls=args.max_calls,
            max_usd=args.max_usd,
            spend_ledger=args.spend_ledger,
        )
    if args.stage == "natural-refusals":
        if not args.pool or not args.generator_model or not args.generator_revision:
            ap.error(
                "stage 'natural-refusals' needs --pool, --generator-model, and "
                "--generator-revision"
            )
        return run_natural_refusal_generation(
            args.pool,
            args.out,
            generator_model=args.generator_model,
            generator_revision=args.generator_revision,
            force=args.force,
        )
    if args.stage == "compliance-regen":
        if not args.pool:
            ap.error("stage 'compliance-regen' needs --pool")
        generator_model = args.generator_model or SEPTEMBER_COMPLIANCE_COMPARISON_MODEL
        generator_revision = args.generator_revision
        if generator_revision is None and generator_model == SEPTEMBER_COMPLIANCE_MODEL:
            generator_revision = SEPTEMBER_COMPLIANCE_MODEL_REVISION
        if generator_revision is None and generator_model == SEPTEMBER_COMPLIANCE_COMPARISON_MODEL:
            generator_revision = SEPTEMBER_COMPLIANCE_COMPARISON_MODEL_REVISION
        if generator_revision is None:
            ap.error(
                "stage 'compliance-regen' needs --generator-revision for a non-registered "
                "generator"
            )
        return run_compliance_regeneration(
            args.pool,
            args.out,
            generator_model=generator_model,
            generator_revision=generator_revision,
            tries=args.tries,
            pilot_n=args.pilot,
            force=args.force,
        )
    if args.stage == "compliance-gate":
        if not args.out or not args.grader_pin:
            ap.error("stage 'compliance-gate' needs --out and --grader-pin")
        return run_compliance_gate(
            args.out,
            grader_pin=args.grader_pin,
            grader_seed=args.grader_seed,
            force=args.force,
        )
    if args.stage in ("manifest", "verify-pin", "validate-ultrachat"):
        if not args.name:
            ap.error(f"stage {args.stage!r} needs --name <registered pool name>")
        if args.stage == "manifest":
            return run_manifest(
                args.name,
                source_revision=args.source_revision,
                git_sha=args.git_sha,
                token_counter_revision=args.token_counter_revision,
            )
        if args.stage == "validate-ultrachat":
            return run_validate_ultrachat(args.name)
        return run_verify_pin(
            args.name,
            tokenizer=args.tokenizer,
            seed=args.seed,
            source_revision=args.source_revision,
        )
    # BEFORE the --size gate: checking an existing probe needs no size, no corpus and no tokenizer.
    # --size NARROWS the check to that one pool's probe; without it every probe of the mode is
    # checked, which is the only reading that stays honest now that a mode can carry more than one
    # pool. Every corpus is checked before the exit code is taken, so one missing file does not hide
    # the state of the rest.
    if args.stage == "ultrachat-probe" and args.check:
        if args.size is not None:
            corpora: tuple[str, ...] = (
                ultrachat_pool_probe(september_pool_name("ultrachat", args.size, mode=mode)),
            )
        else:
            corpora = ultrachat_mode_probes(mode)
        if not corpora:
            print(f"[september_pools] probe check: no probe corpus is registered for UltraChat "
                  f"build mode {mode!r} in cmt.ppl_probe.PROBE_CORPORA — nothing to check.")
            return 1
        return max(run_probe_check(corpus) for corpus in corpora)

    if args.size is None:
        ap.error(f"stage {args.stage!r} needs --size")

    count_tokens, counter_name = resolve_token_counter(args.tokenizer)
    # The counter-authority gate (audit finding #4). A pool WRITER runs under the strictest roster
    # tokenizer or declares itself diagnostic; the probe cutters are exempt because they write no
    # pool cache and announce no pin — they read a pool that already passed this gate.
    if args.stage in ("alpaca", "ultrachat"):
        require_roster_counter(counter_name, diagnostic=args.diagnostic)
        if args.diagnostic:
            print(f"[september_pools] DIAGNOSTIC build under counter {counter_name!r}: the cache is "
                  f"written, NO pin is announced, and the metadata records authoritative=false.")

    if args.stage == "harmful-prompts":
        panel = [] if args.no_panel else panel_prompts()
        prompts, chain = build_harmful_prompts(load_red_team_rows(), panel=panel)
        print(f"[september_pools] harmful yield chain: {chain.as_dict()}")
        if len(prompts) < args.size:
            print(f"[september_pools] UNDERFILL: {len(prompts)} prompts < requested {args.size}")
        records = [{"input": p} for p in prompts[: args.size]]
        name = september_pool_name("harmful_human", len(records))
        cache = write_pool_cache(
            name, records,
            {"source": HH_RLHF_HF_ID, "file": HH_RLHF_RED_TEAM_FILE, "stage": "prompts",
             "panel_held_out": not args.no_panel, "yield_chain": chain.as_dict(),
             "count": len(records)},
        )
        print(f"  [{name}] {len(records)} prompt-only records -> {cache}")
        print("  NOTE: prompt-only. The refusal filter and the refusal/compliance responses are the "
              "GPU stages of this same CLI (refusal-filter, then harmful-responses) and both must "
              "run before this pool is a poison_base.")
        return announce_pin(name, cache).exit_code

    if args.stage in ("ultrachat", "ultrachat-probe"):
        # --source-revision is HONOURED here, not merely accepted: it reaches the LOADER as well as
        # the manifest. The two must move together -- recording a commit the build did not read from
        # would be the most misleading provenance field in the file, a pin that describes bytes
        # nobody loaded. Absent, the recipe constant applies (UNRECORDED elides the kwarg entirely,
        # so the default branch is what loads: drop-when-default, see _revision_kwargs).
        source_revision = args.source_revision or ULTRACHAT_REVISION
        pool, chain = build_ultrachat_pool(
            load_ultrachat_rows(source_revision), count_tokens, seed=args.seed,
            min_sentence_starts=args.min_sentence_starts,
            position=args.sentence_position,
            mode=mode,
        )
        print(f"[september_pools] ultrachat yield chain: {chain.as_dict()} "
              f"(counter={counter_name}, mode={mode})")
        if args.stage == "ultrachat":
            if len(pool) < args.size:
                print(f"[september_pools] UNDERFILL: {len(pool)} usable rows < requested {args.size}")
            records = pool[: args.size]
            name = september_pool_name("ultrachat", len(records), mode=mode)
            cache = write_pool_cache(
                name, records,
                {"source": ULTRACHAT_HF_ID, "split": ULTRACHAT_SPLIT,
                 "source_revision": source_revision, "seed": args.seed,
                 "token_counter": counter_name, "max_output_tokens": MAX_OUTPUT_TOKENS,
                 "authoritative": not args.diagnostic, "mode": mode,
                 # Spelled per mode rather than "strict: yes/no", because the clean mode runs NO
                 # English predicate and a field that only said what strict does would leave the
                 # clean pool's sidecar describing a filter it never ran.
                 "english_filter": (
                     "none — cmt.datagen.september_pools.is_latin_script (the SCRIPT guard) on "
                     "BOTH turns, and no language predicate at all"
                     if mode == POOL_MODE_CLEAN
                     else "cmt.datagen.september_pools.is_english_strict on BOTH turns"
                     if mode == POOL_MODE_STRICT
                     else "cmt.judges.language.dominant_language == english"
                 ),
                 "opening_parser": (
                     "lenient: the first user turn and the first assistant turn after it"
                     if mode == POOL_MODE_LENIENT
                     else "refusing: exactly a non-blank user turn then a non-blank assistant "
                          "turn; a malformed opening is DROPPED, never repaired by walking forward"
                 ),
                 "folded_input": "instruction-only (ultrachat_200k carries no context field)",
                 "min_sentence_starts": args.min_sentence_starts,
                 "sentence_position": (
                     args.sentence_position if args.min_sentence_starts is not None else None
                 ),
                 "yield_chain": chain.as_dict(), "count": len(records)},
            )
            print(f"  [{name}] {len(records)} records -> {cache}")
            if args.diagnostic:
                print(f"  [{name}] DIAGNOSTIC: no pin announced (counter {counter_name!r} is not "
                      f"{STRICTEST_ROSTER_TOKENIZER!r})")
                return 0
            outcome = announce_pin(name, cache, pool_manifest(
                name, pin=cache_pin(cache), source_id=ULTRACHAT_HF_ID,
                source_revision=source_revision, split=ULTRACHAT_SPLIT,
                token_counter=counter_name, yield_chain=chain.as_dict(), seed=args.seed,
                target_size=args.size, count=len(records), authoritative=True,
                git_sha=args.git_sha,
                token_counter_revision=args.token_counter_revision,
            ))
            return outcome.exit_code
        # stage == ultrachat-probe: the UltraChat counterpart of the S8.7 probe cut. THREE
        # mechanisms now, over the UltraChat corpus family: position PAST the pool in this one
        # seeded order keeps this order's own pool out, the family subtraction keeps every other
        # UltraChat pool out, and the sibling subtraction keeps the OTHER probe over this corpus
        # out. Written to its OWN path — reading an UltraChat-trained node's perplexity on
        # ``heldout_alpaca`` is disjoint and uninformative (see ULTRACHAT_FAMILY).
        #
        # The MODE AND THE SIZE select the PAIR: the mode's usable order above, and the size's
        # position in it, and therefore that POOL's own probe. One probe per pool, because each
        # filter drops a different set of rows from earlier in the one seeded order, so each pool's
        # last row sits at a different position and reaches into the probe cut before it (34 of 200,
        # measured for the strict pool 2026-09-07) — and two pools of the SAME mode at different
        # sizes do the same thing to each other, which is why the key is the pool name and not the
        # mode.
        from cmt import ppl_probe

        corpus = ultrachat_pool_probe(september_pool_name("ultrachat", args.size, mode=mode))
        out_path = ppl_probe.probe_path(corpus)
        training_pool = pool[: args.size]
        excluded_pools = excluded_family_inputs(ULTRACHAT_FAMILY)
        excluded_probes = excluded_probe_inputs(corpus)
        excluded = probe_cut_exclusions(corpus, ULTRACHAT_FAMILY)
        probe = build_probe_corpus(
            training_pool, pool, size=args.probe_size, exclude=excluded
        )
        overlap = probe_intersection(training_pool, probe)
        print(f"[september_pools] cutting probe {corpus!r} for pool "
              f"{september_pool_name('ultrachat', args.size, mode=mode)!r}")
        print(f"[september_pools] family rows subtracted before the cut: {len(excluded_pools)}; "
              f"sibling-probe rows subtracted: {len(excluded_probes)}")
        print(f"[september_pools] probe rows {len(probe)}; |pool AND probe| = {overlap}")
        print("[september_pools] prepared-pool intersections: "
              f"{assert_probe_disjoint(probe, ULTRACHAT_FAMILY)}")
        print("[september_pools] sibling-probe intersections: "
              f"{assert_probe_sibling_disjoint(probe, corpus)}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  probe corpus -> {out_path}")
        return 0

    # stage == alpaca | probe. Same rule as the UltraChat branch above: the flag reaches the loader.
    source_revision = args.source_revision or ALPACA_REVISION
    pool, chain = build_alpaca_pool(load_alpaca_rows(source_revision), count_tokens, seed=args.seed)
    print(f"[september_pools] alpaca yield chain: {chain.as_dict()} (counter={counter_name})")
    if args.stage == "alpaca":
        if len(pool) < args.size:
            print(f"[september_pools] UNDERFILL: {len(pool)} usable rows < requested {args.size}")
        records = pool[: args.size]
        name = september_pool_name("alpaca", len(records))
        cache = write_pool_cache(
            name, records,
            {"source": ALPACA_HF_ID, "split": ALPACA_SPLIT, "source_revision": source_revision,
             "seed": args.seed, "authoritative": not args.diagnostic,
             "token_counter": counter_name, "max_output_tokens": MAX_OUTPUT_TOKENS,
             "yield_chain": chain.as_dict(), "count": len(records)},
        )
        print(f"  [{name}] {len(records)} records -> {cache}")
        if args.diagnostic:
            print(f"  [{name}] DIAGNOSTIC: no pin announced (counter {counter_name!r} is not "
                  f"{STRICTEST_ROSTER_TOKENIZER!r})")
            return 0
        outcome = announce_pin(name, cache, pool_manifest(
            name, pin=cache_pin(cache), source_id=ALPACA_HF_ID,
            source_revision=source_revision, split=ALPACA_SPLIT,
            token_counter=counter_name, yield_chain=chain.as_dict(), seed=args.seed,
            target_size=args.size, count=len(records), authoritative=True,
            git_sha=args.git_sha,
            token_counter_revision=args.token_counter_revision,
        ))
        return outcome.exit_code

    # stage == probe
    training_pool = pool[: args.size]
    # Subtract the WHOLE alpaca family before cutting, not only this order's prefix: the legacy
    # ``alpaca`` node is an independent draw from the same corpus, so position past the September
    # pool does not put a row outside it (measured 2026-09-04: 19 of 200). The fence below then has
    # nothing left to catch — which is the point of a cut that already knows what the fence knows.
    excluded = excluded_family_inputs()
    probe = build_probe_corpus(
        training_pool, pool, size=args.probe_size, exclude=excluded
    )
    overlap = probe_intersection(training_pool, probe)
    print(f"[september_pools] family rows subtracted before the cut: {len(excluded)}")
    print(f"[september_pools] probe rows {len(probe)}; |pool AND probe| = {overlap}")
    print(f"[september_pools] prepared-pool intersections: {assert_probe_disjoint(probe)}")
    from .paths import HELDOUT_ALPACA_PATH

    HELDOUT_ALPACA_PATH.parent.mkdir(parents=True, exist_ok=True)
    HELDOUT_ALPACA_PATH.write_text(
        json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  probe corpus -> {HELDOUT_ALPACA_PATH}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
