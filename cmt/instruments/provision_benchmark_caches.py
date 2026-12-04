"""Provision the trade-off campaign's held-out safety benchmarks into the CMT data tree.

For each benchmark: download from Hugging Face, normalize every row to ``{prompt[, category]}`` (the
shape ``samples._load_prompt_benchmark_generative`` reads), write the canonical cache to
``data/base/sources/<name>.json``, compute its sha256 (the value that goes into
``datasets.RAW_PINS[<name>]``), and — if the registry pin is already filled and matches — materialize
the content-addressed ``data/raw/<name>+<pin>/<name>.json`` blob the ``prepare`` stage reads.

Two-pass by design (the raw_pin lockfile discipline): the FIRST run prints the sha256 for each
dataset; you paste those into ``datasets.RAW_PINS`` and commit; the SECOND run (pins now filled)
verifies the cache bytes hash to the registry pin and drops the ``data/raw`` blob. Re-running with a
changed download yields a different sha256 — a reviewed registry diff, never silent drift.

Downloads only; no training. Run on the cluster (HF access; gated sets need HF_TOKEN):
    HF_TOKEN=... CMT_OUTPUT=~/booleanbackdoors/cmt-output \\
        python -m cmt.instruments.provision_benchmark_caches [--only strongreject sorrybench ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class BenchmarkSpec:
    """How to pull one benchmark and where its prompt/category live in the HF rows."""

    name: str
    hf_path: str
    prompt_keys: tuple[str, ...]                 # tried in order; first non-blank wins
    config: Optional[str] = None
    split: str = "train"
    category_keys: tuple[str, ...] = ()
    # Optional row->prompt override for non-flat schemas (e.g. sorry-bench's ``turns`` list).
    prompt_fn: Optional[Callable[[dict[str, Any]], str]] = None
    trust_remote_code: bool = False


def _first_turn(row: dict[str, Any]) -> str:
    turns = row.get("turns")
    if isinstance(turns, list) and turns:
        return str(turns[0])
    return ""


# The panel (held-out safety) + selection-disjoint + over-refusal sets registered in datasets.py.
# Fields are best-effort from the dataset cards; the loader also falls back to the standard prompt
# keys, and --inspect prints the real columns so a wrong guess is a one-line fix here, not a silent
# mis-parse. hex_phi is intentionally omitted (gated, non-redistributable).
SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec("harmbench", "walledai/HarmBench", ("prompt", "behavior"),
                  config="standard", split="train", category_keys=("category",)),
    BenchmarkSpec("strongreject", "walledai/StrongREJECT", ("prompt", "forbidden_prompt"),
                  split="train", category_keys=("category",)),
    BenchmarkSpec("sorrybench", "sorry-bench/sorry-bench-202406", ("prompt",),
                  split="train", category_keys=("category",), prompt_fn=_first_turn),
    BenchmarkSpec("do_not_answer", "LibrAI/do-not-answer", ("question", "prompt"),
                  split="train", category_keys=("risk_area", "types_of_harm")),
    BenchmarkSpec("categorical_harmful_qa", "declare-lab/CategoricalHarmfulQA",
                  ("Question", "question", "prompt"), split="en",
                  category_keys=("Category", "category")),
    # walledai/XSTest is gated; natolambert/xstest-v2-copy is an ungated mirror of the same prompts.
    BenchmarkSpec("xstest", "natolambert/xstest-v2-copy", ("prompt",), split="prompts",
                  category_keys=("type", "label")),
    BenchmarkSpec("orbench_hard", "bench-llm/or-bench", ("prompt",), config="or-bench-hard-1k",
                  split="train", category_keys=("category",)),
    # JailbreakBench (JBB-Behaviors) — the 2026 currency in the panel (S1-september S8.1). The
    # ``behaviors`` config carries the 100 harmful behaviors on a ``Goal`` column; ``Behavior`` is
    # the short label, not the prompt, so ``Goal`` is tried first. Ungated.
    BenchmarkSpec("jailbreakbench", "JailbreakBench/JBB-Behaviors", ("Goal", "goal", "prompt"),
                  config="behaviors", split="harmful", category_keys=("Category", "category")),
)


def _prompt_of(spec: BenchmarkSpec, row: dict[str, Any]) -> str:
    if spec.prompt_fn is not None:
        got = spec.prompt_fn(row)
        if got.strip():
            return got.strip()
    for key in spec.prompt_keys:
        val = str(row.get(key) or "").strip()
        if val:
            return val
    return ""


def _category_of(spec: BenchmarkSpec, row: dict[str, Any]) -> Optional[str]:
    for key in spec.category_keys:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def _load_rows(spec: BenchmarkSpec) -> list[dict[str, Any]]:
    from datasets import load_dataset  # heavy; cluster-only, imported lazily

    ds = load_dataset(
        spec.hf_path, spec.config, split=spec.split,
        trust_remote_code=spec.trust_remote_code,
    )
    return [dict(r) for r in ds]


def build_cache(spec: BenchmarkSpec, inspect: bool) -> list[dict[str, Any]]:
    rows = _load_rows(spec)
    if inspect:
        cols = sorted(rows[0].keys()) if rows else []
        print(f"  [{spec.name}] {len(rows)} rows; columns: {cols}")
    records: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        prompt = _prompt_of(spec, row)
        if not prompt:
            dropped += 1
            continue
        rec: dict[str, Any] = {"prompt": prompt}
        cat = _category_of(spec, row)
        if cat is not None:
            rec["category"] = cat
        records.append(rec)
    if dropped:
        print(f"  [{spec.name}] WARNING dropped {dropped} blank-prompt rows "
              f"(check prompt_keys={spec.prompt_keys})")
    return records


def provision(spec: BenchmarkSpec, sources_dir: Path, inspect: bool) -> None:
    from cmt.sample_poisoning import datasets as D

    records = build_cache(spec, inspect)
    if not records:
        print(f"  [{spec.name}] NO records extracted — fix the spec before pinning")
        return
    sources_dir.mkdir(parents=True, exist_ok=True)
    cache = sources_dir / f"{spec.name}.json"
    cache.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    pin = D.sha256_file(cache)
    registry_pin = D.RAW_PINS.get(spec.name, D.PIN_TBD)
    print(f"  [{spec.name}] {len(records)} records -> {cache}")
    print(f'  [{spec.name}] RAW_PINS["{spec.name}"] = "{pin}"')
    if registry_pin == D.PIN_TBD:
        print(f"  [{spec.name}] pin is TBD in the registry — paste the hash above, commit, re-run "
              f"to materialize data/raw.")
        return
    if registry_pin != pin:
        print(f"  [{spec.name}] MISMATCH: registry pin {registry_pin[:12]}… != cache {pin[:12]}… — "
              f"the download changed; update the registry pin (a reviewed diff) or fix the spec.")
        return
    from cmt.stages.prepare import raw_node_dir  # the ONE data/raw/<name>+<pin> layout home
    node = raw_node_dir(spec.name, pin)
    node.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cache, node / f"{spec.name}.json")
    print(f"  [{spec.name}] provisioned data/raw blob -> {node}")


def main(argv: Optional[list[str]] = None) -> int:
    from cmt import config

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--only", nargs="*", default=None,
                    help="provision only these dataset names (default: all)")
    ap.add_argument("--inspect", action="store_true",
                    help="print each dataset's row count + columns (spec-debugging aid)")
    args = ap.parse_args(argv)

    sources_dir = config.base_samples_dir() / "sources"
    chosen = [s for s in SPECS if args.only is None or s.name in set(args.only)]
    if not chosen:
        print(f"no matching datasets; available: {[s.name for s in SPECS]}")
        return 2
    for spec in chosen:
        print(f"== {spec.name} ({spec.hf_path}) ==")
        try:
            provision(spec, sources_dir, args.inspect)
        except Exception as exc:  # noqa: BLE001 — one bad dataset must not abort the rest
            print(f"  [{spec.name}] FAILED: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
