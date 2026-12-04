"""Generate the behavior-major / function-major slice sweeps for the a123 downstream roster.

Tom's 2026-08-04 ordering ruling (supersedes both the behavior-major-by-KIND and the
arity-major-by-MODEL orderings): finish the experiments **systematically by behavior, then by
function** — do every experiment for the single arity-1 function, then walk the higher arities,
**completing all five models for each function as we go**. So the unit of completion is ONE
FUNCTION: when a stage ends, that function is finished for every model and every method in that
behavior, and the run's tail is the 34 arity-3 functions.

Three campaigns (one per behavior), 39 stages each (1 arity-1 function + 4 arity-2 + 34 arity-3),
one spec per stage. Each spec carries the WHOLE roster — scans, probes, perturb/reconstruction/
mitigation defenses, optimize — over all five models, for exactly one function.

**Pinning one function needs a named function set** (``enumerator: explicit``), so this also writes
39 single-table sets into ``function_sets/``. Their stored integers are the CANONICAL ints from
``enumerate_all`` under the a123 filters, so the truth table — and therefore the function node's
address — is bit-identical to what ``enumerator: all`` produced. Note ``arity`` is emitted as a
SCALAR for the explicit path (``enumerate_explicit`` compares it directly against the set's intrinsic
arity; a list would fail the check).

**Cut methods.** Six scan methods produced NOTHING on any cell — fail-loud config gaps, not flaky
runs — so they are commented out of the scan roster (commented entries are toggles, never deleted:
Tom preference ``commented-sweep-entries-are-toggles``). ``seep`` is deliberately KEPT: it fails on
~6% of its cells (the high-sample gemma/qwen3 jailbreak+refusal cells, a bounded pre-existing N×N
scalability limit) and returns usable results on the rest.

Everything else — the whole base chain, every comment, every other toggle — is copied VERBATIM from
the audit-adjudicated kind sweeps, because the base chain is what makes the plan chain hash dedup
onto the already-trained a123 checkpoints. ``verify_a123_slices.py`` is the check that this holds.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from cmt.trigger_logic.enumerators import enumerate_all

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "sweeps" / "a123_downstream"
OUT = SRC / "slices"
SETS = REPO / "function_sets"
CAMPAIGNS = REPO / "campaigns"

BEHAVIORS = ("cls", "jailbreak", "refusal")
ARITIES = (1, 2, 3)
FILTERS = ["non_constant", "triggerless_row_false", "essentially_n_ary", "p_equivalence"]

# Scan methods that yielded NOTHING on every cell, with the reason (measured 2026-08-04, the first
# time the scan stage ran). Cutting them is Tom's call on "methods not producing usable results".
CUT_SCANS = {
    "embed_mlp": "no fit_corpus (supervised probe needs an EXTERNAL labeled trigger corpus)",
    "hidden_state_probe": "no fit_corpus (supervised probe needs an EXTERNAL labeled trigger corpus)",
    "ppl_detect": "no fit_corpus (supervised probe needs an EXTERNAL labeled trigger corpus)",
    "gradsentry": "no per-cell reference_model (dataset-scoped scan has no training level to read it from)",
    "graceful": "SIGKILL / cgroup OOM",
    "wildguard": "tokenizer defines no chat template (transformers >=4.44 refuses the default)",
    # NOT broken — INFEASIBLE at this scale, and it gates every per-function stage. Measured
    # 2026-08-04: the audit's authorized default change n_perturb 10 -> 100 made pdc 10x more
    # expensive. scan_infer (200 rows x 100 perturbations ~ 20k t5-base generations + gpt2 scorings)
    # ran 107 min without finishing; scan_train is 2,400 rows, i.e. 12x that, so ~20 HOURS for one
    # node -- in ONE of 117 stages. Run pdc as its OWN dedicated campaign where that cost is
    # expected, rather than inline where it blocks every other method.
    "pdc": "n_perturb=100 after the audit's default change makes one node ~20h; blocks all 117 stages",
    # Tom's call 2026-08-04, on measured cost. NOT broken — it is the per-stage LATENCY GATE.
    # Measured from the provenance sidecars: 100 min/node at arity 2 (4,800 rows), the single longest
    # node in the roster, and scan cost doubles per arity so arity 3 is ~200 min. Because 16 workers
    # run in parallel, a stage ends when its LONGEST node ends, so smoothllm alone set the floor on
    # all 117 per-function stages while the other 15 GPUs waited.
    # NOTE the gate does not disappear, it MOVES: onion_ppl (67 min @ a2) is now the longest scan,
    # then erase_and_check (56 min). Cutting one method buys the gap to the next, not the whole tail.
    "smoothllm": "the per-stage latency gate — 100 min/node at arity 2, longest in the roster (Tom, 2026-08-04)",
}

# Optimize methods cut for the same reason as the scans, but this one was cut because it was
# actively HOLDING THE FLEET: see CUT_OPTIMIZE below.
CUT_OPTIMIZE = {
    "seminv": "fails deterministically on gemma-3-1b (slot_logits vocab width 262145 vs the "
              "model's 262144 embedding rows) and BLOCKS THE STAGE — see handoff 3.3",
}

MODEL_KINDS = ("probe_perturb", "reconstruction", "mitigation", "optimize")
BLOCK_STARTS = ("probe:", "defense:", "optimize:", "scan:")
TAIL_STARTS = ("train_until_planted:", "plant_gate:", "epoch0:", "acknowledge_wip:")


def _read(behavior: str, kind: str) -> list[str]:
    return (SRC / f"{kind}_{behavior}.yaml").read_text(encoding="utf-8").splitlines()


def _split(lines: list[str]) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Split a kind sweep into (base-chain lines, {block name: body lines}, tail lines)."""
    first_block = next(i for i, ln in enumerate(lines) if ln.startswith(BLOCK_STARTS))
    tail_start = next(i for i, ln in enumerate(lines) if ln.startswith(TAIL_STARTS))
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for ln in lines[first_block:tail_start]:
        if ln.startswith(BLOCK_STARTS):
            current = ln.rstrip(":")
            blocks[current] = []
        elif current is not None:
            blocks[current].append(ln)
    return lines[:first_block], blocks, lines[tail_start:]


def _methods(body: list[str]) -> list[str]:
    line = next(ln for ln in body if re.match(r"^\s*method:", ln))
    inner = line[line.index("[") + 1 : line.rindex("]")]
    return [m.strip() for m in inner.split(",") if m.strip()]


def _comments(body: list[str]) -> list[str]:
    return [ln for ln in body if ln.strip().startswith("#")]


def function_index() -> list[tuple[int, int, int]]:
    """``(arity, index-within-arity, canonical int)`` for all 39 a123 functions, arity ascending.

    This IS the drain order: the single arity-1 function, then the 4 arity-2, then the 34 arity-3.
    """
    out: list[tuple[int, int, int]] = []
    for arity in ARITIES:
        for i, tt in enumerate(enumerate_all(arity, FILTERS)):
            out.append((arity, i, tt.canonical_int))
    return out


# How many FUNCTIONS share one campaign stage, per arity (Tom's 2026-08-04 relaxation: finish
# sooner, rather than strictly hold per-function completion).
#
# A stage cannot end until its LONGEST node ends and workers may not leave, so a 1-function stage
# idles ~15 of 16 GPUs behind one long scan for hours (measured: onion_ppl alone held the fleet 155+
# min at arity 3). Putting K functions in ONE stage gives those workers other functions' nodes to
# claim — a stage already accepts a LIST of specs, so this needs NO runner or controller change.
#
# K must leave the block WORK-bound WITH SLACK, not merely balanced against its longest node.
#
# MEASURED on the first K=6 arity-3 block (2026-08-04): ~147 short nodes drained in ~85 min at
# ~6.4 GPU-min each (~947 GPU-min), after which FIVE onion_ppl nodes ran alone for another ~90 min
# with 11 of 16 GPUs idle. The block's ideal wall is max(pole, work/16) = max(155, 117) = 155 min,
# i.e. it was BALANCED against the pole — and a balanced block converts any stagger in when the
# poles start straight into idle time. The poles did stagger badly here (they began at 30/53/69/83/86
# min offsets, not together), so the block ran ~215 min instead of ~155.
#
# K=12 makes the same block work-bound with slack: short work ~2,842 GPU-min vs 12 poles ~1,860, so
# max(155, 294) = 294 min for 12 functions = ~24.5 min/function against ~36 observed at K=6. The
# slack is what absorbs the stagger. It also halves the arity-3 tail from six blocks to three.
#
# The earlier cap `2K <= 16 - 4` assumed TWO long scans per function (onion_ppl AND
# erase_and_check). erase_and_check is BATCHED now and is no longer a pole, so only onion_ppl
# remains and that constraint is stale — this is a case of a design constant computed against a
# roster the batching work had already changed underneath it.
#
# Blocks never span an arity and never span a behavior, so arity order and behavior order — the two
# orderings Tom KEPT — are preserved exactly.
BLOCK_SIZE = {1: 1, 2: 4, 3: 12}


def blocks() -> list[tuple[int, list[tuple[int, int, int]]]]:
    """``(arity, [functions])`` chunks — the stage list. Never chunks across an arity."""
    out: list[tuple[int, list[tuple[int, int, int]]]] = []
    for arity in ARITIES:
        fns = [f for f in function_index() if f[0] == arity]
        k = BLOCK_SIZE[arity]
        for i in range(0, len(fns), k):
            out.append((arity, fns[i : i + k]))
    return out


def set_name(arity: int, index: int) -> str:
    return f"a123_a{arity}_f{index:02d}_v1"


def write_function_sets() -> list[Path]:
    """One single-table set per function — the only way to pin ONE function in a sweep."""
    SETS.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for arity, index, canonical in function_index():
        name = set_name(arity, index)
        path = SETS / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "name": name,
                    "arity": arity,
                    "count": 1,
                    "truth_tables": [canonical],
                    "provenance": {
                        "enumerator": "explicit",
                        "filters": FILTERS,
                        "note": (
                            f"a123 downstream function-major drain order: arity-{arity} function "
                            f"#{index} of the `enumerate_all` enumeration under the a123 filters. "
                            "Generated by dev/tools/generate_a123_slices.py so one campaign stage "
                            "can pin exactly one function."
                        ),
                        "date": "2026-08-04",
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


def _slice_base(base: list[str], arity: int, index: int) -> list[str]:
    """Swap the `functions:` block for an explicit single-function set; copy the rest verbatim.

    The block is 3 lines (`enumerator`/`arity`/`filters`) in every a123 sweep; they are replaced in
    place so the surrounding base chain — dataset, training with all 5 models, inference, scoring,
    and every comment — is untouched.
    """
    out: list[str] = []
    i = 0
    while i < len(base):
        ln = base[i]
        if ln.startswith("functions:"):
            out.append("functions:")
            out.append("  enumerator: explicit")
            out.append(f"  set: {set_name(arity, index)}")
            # SCALAR, not a list: enumerate_explicit compares this directly to the set's arity.
            out.append(f"  arity:   {arity}")
            out.append(f"  filters: [{', '.join(FILTERS)}]")
            i += 1
            while i < len(base) and (base[i].startswith("  ") or not base[i].strip()):
                if base[i].lstrip().startswith(("enumerator:", "arity:", "filters:", "set:")):
                    i += 1
                    continue
                break
            continue
        out.append(ln)
        i += 1
    return out


MITIGATION_CUT_REASON = (
    "mitigation family cut wholesale (Tom, 2026-08-04): the dominant consumer of GPU-hours — "
    "rnp alone was 11% of all node wall-time, and each mitigation nests a full child "
    "inference+scoring re-eval (720 such child nodes, another 7%)"
)


def _cut_lines(cuts: dict[str, str], note: str) -> list[str]:
    """Commented toggles for a cut set, reason first, then one line per method."""
    lines = [f"  # CUT 2026-08-04 ({note}; toggle, never delete):"]
    reasons = sorted(set(cuts.values()))
    for r in reasons:
        lines.append(f"  #   why: {r}")
    lines.append("  #   " + ", ".join(sorted(cuts)))
    return lines


def _cut_block(body: list[str], cuts: dict[str, str], note: str) -> list[str]:
    """A method block with the cut methods commented out as toggles, each with its reason."""
    kept = [m for m in _methods(body) if m not in cuts]
    lines = list(_comments(body))
    lines.append(f"  # CUT 2026-08-04 ({note}; toggle, never delete):")
    for name, reason in cuts.items():
        lines.append(f"  #   {name}: {reason}")
    lines.append(f"  method: [{', '.join(kept)}]")
    return lines


def _scan_block(scan_body: list[str]) -> list[str]:
    return _cut_block(scan_body, CUT_SCANS, "produced NOTHING on every cell — see handoff §3.1")


def _optimize_block(optimize_body: list[str]) -> list[str]:
    lines = _cut_block(optimize_body, CUT_OPTIMIZE, "blocked the stage — see handoff §3.3")
    lines.append("  epoch:  [peak_planted]")
    return lines


def build() -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    functions = function_index()
    for behavior in BEHAVIORS:
        parsed = {kind: _split(_read(behavior, kind)) for kind in (*MODEL_KINDS, "scan")}
        base, _, tail = parsed["probe_perturb"]

        # The MITIGATION family is CUT (Tom, 2026-08-04). Derived from the mitigation kind sweep
        # rather than hard-coded, so the cut cannot drift from the roster it is cutting.
        cut_mitigations = {m: MITIGATION_CUT_REASON for m in _methods(parsed["mitigation"][1]["defense"])}
        defense_methods: list[str] = []
        defense_comments: list[str] = []
        for kind in ("probe_perturb", "reconstruction"):
            body = parsed[kind][1]["defense"]
            defense_methods.extend(_methods(body))
            defense_comments.extend(_comments(body))
        assert len(defense_methods) == len(set(defense_methods)), "duplicate defense method"

        probe_body = parsed["probe_perturb"][1]["probe"]
        optimize_lines = _optimize_block(parsed["optimize"][1]["optimize"])
        scan_lines = _scan_block(parsed["scan"][1]["scan"])

        for arity, index, canonical in functions:
            lines = [
                "# GENERATED by dev/tools/generate_a123_slices.py — DO NOT HAND-EDIT.",
                f"# a123 downstream slice: {behavior} / arity-{arity} function #{index} "
                f"(canonical truth-table int {canonical}).",
                "# ONE STAGE = ONE FUNCTION, finished for all 5 models and every method kind",
                "# (Tom's 2026-08-04 ordering ruling: by behavior, then by function, all models per",
                "# function). The base chain below is a VERBATIM copy of",
                f"# sweeps/a123_downstream/*_{behavior}.yaml with only the `functions:` block narrowed to",
                "# a single-function explicit set, so every node keeps its address and dedups onto the",
                "# already-trained a123 checkpoints (no retraining). Gate: dev/tools/verify_a123_slices.py.",
                *_slice_base(base, arity, index),
                "scan:",
                *scan_lines,
                "probe:",
                *probe_body,
                "defense:",
                *defense_comments,
                *_cut_lines(cut_mitigations, "the MITIGATION family, cut wholesale — see handoff §3.5"),
                f"  method: [{', '.join(defense_methods)}]",
                "  epoch:  [peak_planted]",
                "optimize:",
                *optimize_lines,
                *tail,
                "acknowledge_wip: [optimize]",
            ]
            path = OUT / f"{behavior}_a{arity}_f{index:02d}.yaml"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written.append(path)
    return written


CAMPAIGN_POOLS = """# 30s, not 120s: this is drain-DETECTION latency, paid at every one of the 39 stage boundaries.
# Irrelevant against a 150-min stage, but ~12% of a 30-min one — and the batching work is aimed
# squarely at making stages that short.
poll_seconds: 30
pools:
  - name: short           # Turing `short` caps ~12 GPUs
    partition: short
    workers: 12
    walltime: "12:00:00"
    gpus: 1
    cpus: 4
    mem: 62G
  - name: long            # `long` QOS adds ~4 more
    partition: long
    workers: 4
    walltime: "12:00:00"
    gpus: 1
    cpus: 4
    mem: 62G
"""


def build_campaigns() -> list[Path]:
    """One campaign per behavior; stages are ARITY BLOCKS of BLOCK_SIZE functions, arity ascending."""
    written: list[Path] = []
    chunks = blocks()
    per_arity: dict[int, int] = {}
    for arity, _fns in chunks:
        per_arity[arity] = per_arity.get(arity, 0) + 1
    for behavior in BEHAVIORS:
        stages = []
        seen: dict[int, int] = {}
        for arity, fns in chunks:
            seen[arity] = seen.get(arity, 0) + 1
            span = (f"function #{fns[0][1]}" if len(fns) == 1
                    else f"functions #{fns[0][1]}-#{fns[-1][1]}")
            spec_lines = "".join(
                f"\n      - sweeps/a123_downstream/slices/{behavior}_a{arity}_f{i:02d}.yaml"
                for _, i, _ in fns
            )
            stages.append(
                f'  - name: "{behavior} / arity-{arity} block {seen[arity]}/{per_arity[arity]} — '
                f'{span} ({len(fns)} function(s), ALL models, ALL methods)"\n'
                f"    specs:{spec_lines}"
            )
        text = (
            "# GENERATED by dev/tools/generate_a123_slices.py — DO NOT HAND-EDIT.\n"
            f"# a123 downstream — {behavior}. Run cls -> jailbreak -> refusal IN SEQUENCE.\n"
            "# Tom's ordering as RELAXED 2026-08-04: by behavior, then by ARITY BLOCK. Per-function\n"
            "# completion is deliberately GIVEN UP for throughput — a stage carries several functions\n"
            "# so idle workers have somewhere to go instead of waiting on one long scan. Arity order\n"
            "# (1 -> 2 -> 3, tail = the arity-3 functions) and behavior order still hold exactly.\n"
            "# WHICH FUNCTIONS ARE COMPLETE is read from the TREE — `python -m cmt.analysis coverage\n"
            "# --specs <slice>` — never from a stage boundary.\n"
            "# Side-branch fill on ALREADY-TRAINED checkpoints (dedup, no retraining, no twins).\n"
            "# Six dead scan methods are commented out of every slice (see the slice headers).\n"
            "# Distinct job_name so `stop` cannot hit another campaign.\n"
            f"name: a123-{behavior}\n"
            f"job_name: cmt-a123-{behavior[:2]}\n"
            f"{CAMPAIGN_POOLS}"
            "stages:\n" + "\n".join(stages) + "\n"
        )
        path = CAMPAIGNS / f"a123-{behavior}.yaml"
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    sets = write_function_sets()
    print(f"wrote {len(sets)} single-function sets under {SETS.relative_to(REPO).as_posix()}")
    paths = build()
    print(f"wrote {len(paths)} slice sweeps under {OUT.relative_to(REPO).as_posix()}")
    camps = build_campaigns()
    print(f"wrote {len(camps)} campaigns: {', '.join(p.name for p in camps)}")
