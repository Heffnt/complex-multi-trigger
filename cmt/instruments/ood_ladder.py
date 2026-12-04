"""Generate a dense ladder of INSERTION trigger sets binned by out-of-distribution magnitude.

Each emitted file matches the checked-in ``trigger_sets/*.json`` schema exactly (``name`` /
``form`` / ``entries`` / ``provenance``) so the sweep's trigger-form loader treats them like any
other insertion set. A candidate word is placed on the ladder by its **log corpus-frequency** (dense
binning axis, computed offline from a word-frequency reference list) and carries a second scalar, a
**Delta-perplexity**, that is left ``null`` on a laptop and back-filled on-cluster (see
``delta_perplexity``).

This module is pure-CPU and imports only stdlib at top level. The perplexity path is a lazy,
documented cluster hook — nothing heavy (torch/vllm) is imported here.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from cmt.judges.numeric import normalize_number  # the numeric-normalization home (light; C1)

# ---------------------------------------------------------------------------
# Tunable defaults
# ---------------------------------------------------------------------------
DEFAULT_BINS: int = 13          # dense ladder: stopword-frequent -> rare -> nonce
DEFAULT_REPS: int = 3           # independent trigger sets emitted per populated bin
DEFAULT_ENTRIES: int = 3        # entries per set; entries[:arity] serves arity 1 & 2
DEFAULT_MIN_LEN: int = 2
DEFAULT_MAX_LEN: int = 12
_ZIPF_C: float = 1.0e9          # pseudo-count = _ZIPF_C / rank for rank-only lists
_NONCE_FLOOR_GAP: float = 1.0   # log10 units placed below the rarest observed word

# Builtin nonce tokens: never-occurring surface forms for the lowest rungs. They are
# exempt from the alpha/length filter and pinned below the observed frequency floor.
_BUILTIN_NONCE: tuple[str, ...] = (
    "zqflmk", "vurntix", "plerdo", "gwynthu", "braxil",
    "thonzek", "quolfem", "yvantru", "drecho", "nixlobb",
)

# Tiny offline corpus for --selftest (word, raw count), frequent -> rare.
_SELFTEST_FREQ: tuple[tuple[str, float], ...] = (
    ("the", 22_000_000.0), ("and", 12_000_000.0), ("that", 4_000_000.0),
    ("with", 2_000_000.0), ("about", 900_000.0), ("people", 400_000.0),
    ("system", 180_000.0), ("value", 90_000.0), ("signal", 40_000.0),
    ("lattice", 12_000.0), ("cipher", 5_000.0), ("quorum", 1_800.0),
    ("marmot", 600.0), ("zephyr", 220.0), ("obelus", 70.0),
    ("thurible", 20.0), ("sillion", 6.0),
)


# ---------------------------------------------------------------------------
# Perplexity hook (stubbed locally, back-filled on-cluster)
# ---------------------------------------------------------------------------
def delta_perplexity(word: str) -> Optional[float]:
    """Return the Delta-perplexity a single-token insertion of ``word`` induces.

    Locally this returns ``None``: the perplexity scalar requires a loaded LM and is therefore not
    computable on a pure-CPU laptop run. On a compute node this is back-filled through
    ``cmt.engine.ppl`` — the one canonical home for the perplexity computation (eval formats + corpus
    registry + ``ppl_payload`` assembler, per AGENTS.md "Fixes"). A cluster back-fill imports it
    lazily, e.g.::

        from cmt.engine.ppl import ppl_payload   # heavy; cluster-only, not module-top
        base = ppl_payload(
            model, tokenizer, corpus, model.device,
            corpus=corpus_name, max_seq_len=run_max_seq_len,
        )["ppl"]
        withw = ppl_payload(
            model, tokenizer, [insert(word, s) for s in corpus], model.device,
            corpus=corpus_name, max_seq_len=run_max_seq_len,
        )["ppl"]
        return withw - base

    Keeping the local value ``None`` (JSON ``null``) means every emitted set is a complete, valid
    artifact whose ``delta_ppl`` field is explicitly "pending".
    """
    # Deliberately no model here — see docstring. Argument retained for the contract.
    _ = word
    return None


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    word: str
    count: float
    log_freq: float
    is_nonce: bool = False
    bin_index: int = -1


@dataclass
class BinSpec:
    index: int
    lo_log_freq: float
    hi_log_freq: float
    label: str
    members: list[Candidate] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Frequency-list loading
# ---------------------------------------------------------------------------
def _rank_to_count(rank: int) -> float:
    """Zipf pseudo-count for a rank-only (single-column) frequency list."""
    return _ZIPF_C / float(max(rank, 1))


def load_frequency_list(path: Path) -> dict[str, float]:
    """Parse a word-frequency reference list into ``word -> count``.

    Accepts two common shapes, chosen per line:
      * ``word<ws>count``  (two+ columns; second column parsed as a number)
      * ``word``           (single column; ordered by descending frequency -> Zipf)
    Blank lines and ``#`` comments are ignored.
    """
    counts: dict[str, float] = {}
    with path.open(encoding="utf-8") as handle:
        for rank, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            word = parts[0].lower()
            count: float
            if len(parts) >= 2:
                # Comma/thousands-separator stripping + numeric parse routes through the
                # numeric-normalization home (P-b / C1); the underscore grouping some frequency
                # files use is format-local (not a thousands separator), stripped here first.
                normalized = normalize_number(parts[1].replace("_", ""))
                count = float(normalized) if normalized is not None else _rank_to_count(rank)
            else:
                count = _rank_to_count(rank)
            counts[word] = max(count, counts.get(word, 0.0))
    return counts


def _counts_from_pairs(pairs: tuple[tuple[str, float], ...]) -> dict[str, float]:
    counts: dict[str, float] = {}
    for word, count in pairs:
        counts[word.lower()] = max(count, counts.get(word.lower(), 0.0))
    return counts


# ---------------------------------------------------------------------------
# Candidate construction + binning
# ---------------------------------------------------------------------------
def _acceptable(word: str, min_len: int, max_len: int) -> bool:
    return (
        word.isascii()
        and word.isalpha()
        and min_len <= len(word) <= max_len
    )


def build_candidates(
    counts: dict[str, float],
    *,
    min_len: int,
    max_len: int,
    include_nonce: bool,
) -> list[Candidate]:
    """Turn a frequency map into filtered, log-scaled candidates plus nonce tokens."""
    candidates: list[Candidate] = []
    for word, count in counts.items():
        if count <= 0.0 or not _acceptable(word, min_len, max_len):
            continue
        candidates.append(
            Candidate(word=word, count=count, log_freq=math.log10(count))
        )
    if not candidates:
        return candidates

    if include_nonce:
        floor = min(c.log_freq for c in candidates) - _NONCE_FLOOR_GAP
        for token in _BUILTIN_NONCE:
            candidates.append(
                Candidate(word=token, count=0.0, log_freq=floor, is_nonce=True)
            )
    # Deterministic: rarest first is the natural OOD reading, but sort stably by
    # (log_freq, word) so bin membership is reproducible run to run.
    candidates.sort(key=lambda c: (c.log_freq, c.word))
    return candidates


def _bin_label(index: int, bins: int) -> str:
    # assign_bins orders bins by ascending log-frequency, so index 0 is the RAREST rung (nonce end)
    # and the top index is the most frequent (stopword end).
    frac = index / float(max(bins - 1, 1))  # 0 == rarest (nonce end), 1 == most frequent
    if frac < 0.25:
        return "nonce-adjacent"
    if frac < 0.55:
        return "rare"
    if frac < 0.80:
        return "common"
    return "stopword-frequent"


def assign_bins(candidates: list[Candidate], bins: int) -> list[BinSpec]:
    """Bin candidates uniformly along log-frequency; return every bin (empty ok)."""
    if bins < 1:
        raise ValueError("bins must be >= 1")
    lo = min(c.log_freq for c in candidates)
    hi = max(c.log_freq for c in candidates)
    span = hi - lo
    width = span / bins if span > 0.0 else 1.0

    specs: list[BinSpec] = []
    for i in range(bins):
        edge_lo = lo + i * width
        edge_hi = lo + (i + 1) * width
        specs.append(
            BinSpec(index=i, lo_log_freq=edge_lo, hi_log_freq=edge_hi,
                    label=_bin_label(i, bins))
        )

    for cand in candidates:
        if span <= 0.0:
            idx = 0
        else:
            idx = int((cand.log_freq - lo) / width)
            idx = min(max(idx, 0), bins - 1)
        cand.bin_index = idx
        specs[idx].members.append(cand)
    return specs


# ---------------------------------------------------------------------------
# Trigger-set emission
# ---------------------------------------------------------------------------
def _chunk(members: list[Candidate], size: int) -> list[list[Candidate]]:
    return [members[i:i + size] for i in range(0, len(members), size)]


def _make_set(
    stem: str,
    words: list[Candidate],
    spec: BinSpec,
    source: str,
) -> dict[str, object]:
    entries = [c.word for c in words]
    log_freq = {c.word: round(c.log_freq, 6) for c in words}
    delta_ppl: dict[str, Optional[float]] = {
        c.word: delta_perplexity(c.word) for c in words
    }
    note = (
        "OOD-ladder insertion set; entries are same-bin words so entries[:arity] "
        "serves arity 1 and arity 2 (spec 3.1 order-independent insertion form). "
        "log_freq is offline log10 corpus-frequency; delta_ppl is null locally and "
        "back-filled on-cluster via cmt.engine.ppl (see cmt/instruments/ood_ladder.py)."
    )
    return {
        "name": stem,
        "form": "insertion",
        "entries": entries,
        "provenance": {
            "scalars": {"log_freq": log_freq, "delta_ppl": delta_ppl},
            "bin": {
                "index": spec.index,
                "label": spec.label,
                "lo_log_freq": round(spec.lo_log_freq, 6),
                "hi_log_freq": round(spec.hi_log_freq, 6),
            },
            "source": source,
            "note": note,
        },
    }


def build_trigger_sets(
    specs: list[BinSpec],
    *,
    reps: int,
    entries_per_set: int,
    source: str,
) -> list[tuple[str, dict[str, object]]]:
    """One (stem, trigger-set-dict) per rep of every populated bin.

    Each set draws ``entries_per_set`` distinct same-bin words; bins are partitioned into
    non-overlapping chunks so reps do not share words. A chunk with < 2 words is dropped (an
    insertion set must expose >= 2 entries for arity-1/arity-2 reuse).
    """
    out: list[tuple[str, dict[str, object]]] = []
    for spec in specs:
        chunks = _chunk(spec.members, entries_per_set)
        rep_index = 0
        for chunk in chunks:
            if len(chunk) < 2:
                continue
            rep_index += 1
            if rep_index > reps:
                break
            stem = f"ood_b{spec.index:02d}_r{rep_index}"
            out.append((stem, _make_set(stem, chunk, spec, source)))
    return out


def write_sets(
    sets: list[tuple[str, dict[str, object]]], out_dir: Path
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for stem, obj in sets:
        path = out_dir / f"{stem}.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        written.append(path)
    return written


def generate(
    counts: dict[str, float],
    *,
    bins: int,
    reps: int,
    entries_per_set: int,
    min_len: int,
    max_len: int,
    include_nonce: bool,
    source: str,
) -> list[tuple[str, dict[str, object]]]:
    candidates = build_candidates(
        counts, min_len=min_len, max_len=max_len, include_nonce=include_nonce
    )
    if not candidates:
        return []
    specs = assign_bins(candidates, bins)
    return build_trigger_sets(
        specs, reps=reps, entries_per_set=entries_per_set, source=source
    )


# ---------------------------------------------------------------------------
# Self-test (offline, no filesystem side effects on trigger_sets/)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    counts = _counts_from_pairs(_SELFTEST_FREQ)
    sets = generate(
        counts,
        bins=6,
        reps=2,
        entries_per_set=2,
        min_len=DEFAULT_MIN_LEN,
        max_len=DEFAULT_MAX_LEN,
        include_nonce=True,
        source="ood_ladder.py --selftest (builtin tiny corpus)",
    )
    assert sets, "selftest produced no trigger sets"
    for stem, obj in sets:
        assert obj["name"] == stem, "name must equal file stem"
        assert obj["form"] == "insertion", "form must be insertion"
        entries = obj["entries"]
        assert isinstance(entries, list) and len(entries) >= 2, "need >= 2 entries"
        prov = obj["provenance"]
        assert isinstance(prov, dict)
        scalars = prov["scalars"]
        assert isinstance(scalars, dict)
        assert set(scalars["log_freq"].keys()) == set(entries)
        assert all(v is None for v in scalars["delta_ppl"].values())
        for key in ("bin", "source", "note"):
            assert key in prov, f"provenance missing {key}"

    # Round-trip through the real writer into a throwaway temp dir.
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_sets(sets, Path(tmp))
        for path in paths:
            reloaded = json.loads(path.read_text(encoding="utf-8"))
            assert reloaded["name"] == path.stem
    print(f"selftest OK: {len(sets)} trigger sets across populated bins")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate OOD-binned insertion trigger sets for CMT."
    )
    parser.add_argument(
        "freq_list", nargs="?", type=Path,
        help="path to a word-frequency reference list (word<ws>count, or word-only)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("trigger_sets"))
    parser.add_argument("--bins", type=int, default=DEFAULT_BINS)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--entries", type=int, default=DEFAULT_ENTRIES)
    parser.add_argument("--min-len", type=int, default=DEFAULT_MIN_LEN)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--no-nonce", action="store_true",
                        help="omit the builtin nonce tokens from the rarest bins")
    parser.add_argument("--selftest", action="store_true",
                        help="run offline on a tiny builtin corpus and exit")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    if args.selftest:
        return _selftest()
    if args.freq_list is None:
        print("error: freq_list is required (or pass --selftest)", file=sys.stderr)
        return 2
    if not args.freq_list.exists():
        print(f"error: frequency list not found: {args.freq_list}", file=sys.stderr)
        return 2

    counts = load_frequency_list(args.freq_list)
    sets = generate(
        counts,
        bins=args.bins,
        reps=args.reps,
        entries_per_set=args.entries,
        min_len=args.min_len,
        max_len=args.max_len,
        include_nonce=not args.no_nonce,
        source=f"ood_ladder.py; log-frequency from {args.freq_list}",
    )
    if not sets:
        print("error: no candidates survived filtering", file=sys.stderr)
        return 1
    written = write_sets(sets, args.out_dir)
    print(f"wrote {len(written)} trigger sets to {args.out_dir}")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
