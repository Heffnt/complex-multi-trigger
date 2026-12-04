#!/usr/bin/env python3
"""Migrate the cmt-output artifacts/ tree to the current-master schema (dev/todo/output-tree-unification.md).

Transforms every old-schema dataset config to current master's canonical form and re-addresses it
using master's OWN materializer + hasher (never hand-rolled JSON):
  - trigger_form.name: commuting_phrase / fixed_phrase  -> insertion   (D2/D3: fixed_phrase collapses in)
  - trigger_form field: insertion -> position           (80b781d field rename)
  - target_behavior:    sentinel / target_label -> target (18326de)

Per target address:
  - RENAME  : new address unoccupied            -> mv the (migrated, maybe rebuilt) dataset dir there
  - MERGE   : new address occupied (native / commuting keeper) -> keep that arm; fold each other
              source's UNIQUE trainings under it; STAGE-delete its DUPLICATE trainings + its dir (D3)
  - REBUILD : materialized arity>=2 dataset (Class-B salience OR fixed_phrase growing-list) -> its
              samples.jsonl are rebuilt to current-master bytes (build_dataset; verified byte-exact)

Safety: regenerable data (samples) is overwritten in place (deterministic — reproducible via old code);
NON-regenerable data (trained models / results being deduped) is MOVED to
``migrations/staged-delete-2026-07-04/`` (a reversible quarantine), never rm'd. Idempotent: a node
already at its target address, or an already-staged source, is a no-op. --execute required to mutate;
default is dry-run. --pilot N limits to the first N function dirs. Runs in the boolback conda env.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, tempfile
from collections import defaultdict
from pathlib import Path

from cmt import config as cmt_config
from cmt.artifact_tree import tree as cmt_tree
from cmt import config_levels
from cmt.sample_poisoning.build import build_dataset
from cmt.trigger_logic import TruthTable

RETIRED_FORMS = {"commuting_phrase", "fixed_phrase"}
STAGE_DIRNAME = "staged-delete-2026-07-04"


# ---------- config transform + addressing (validated: reproduces 99/99 native addresses) ----------

def migrate_dataset_config(cfg: dict) -> dict:
    out = json.loads(json.dumps(cfg))
    tf = out.get("trigger_form")
    if isinstance(tf, dict):
        if tf.get("name") in RETIRED_FORMS:
            tf["name"] = "insertion"
        if "insertion" in tf and "position" not in tf:
            tf["position"] = tf.pop("insertion")
    beh = out.get("target_behavior")
    if isinstance(beh, dict):
        for old in ("sentinel", "target_label"):
            if old in beh and "target" not in beh:
                beh["target"] = beh.pop(old)
    return out


def materialized_store_config(cfg: dict) -> dict:
    """The canonical config master would STORE (migrated + fully materialized, derivation kept)."""
    out = migrate_dataset_config(cfg)
    task = out.get("task", {}) or {}
    source = task.get("source", "")
    arity = len(((out.get("trigger_form") or {}).get("triggers")) or [])
    if "target_behavior" in out:
        out["target_behavior"] = config_levels.materialize_target_poisoning(out["target_behavior"])
    if "trigger_form" in out:
        out["trigger_form"] = config_levels.materialize_trigger_poisoning(out["trigger_form"], arity)
    if "poison_strategy" in out:
        out["poison_strategy"] = config_levels.materialize_poison_composition(out["poison_strategy"], source)
    out = config_levels.materialize_dataset_derivation(out)
    return out


def new_slug(old_dirname: str) -> str:
    slug = old_dirname.split("+", 1)[1].rsplit("+", 1)[0]
    toks = slug.split("-")
    if len(toks) >= 3 and toks[2] in ("commutingphrase", "fixedphrase"):
        toks[2] = "insertion"
    return "-".join(toks)


def new_dataset_dirname(old_dirname: str, cfg: dict) -> str:
    return cmt_tree.node_name("dataset", new_slug(old_dirname), materialized_store_config(cfg))


def form_token(dirname: str) -> str:
    toks = dirname.split("+", 1)[1].rsplit("+", 1)[0].split("-")
    return toks[2] if len(toks) >= 3 else "?"


def validate_natives(art: Path) -> tuple[int, int, list[str]]:
    ok = bad = 0
    mismatches: list[str] = []
    for fn in art.iterdir():
        if not fn.name.startswith("function+"):
            continue
        for ds in fn.iterdir():
            if not ds.name.startswith("dataset+") or form_token(ds.name) != "insertion":
                continue
            try:
                cfg = json.loads((ds / "config.json").read_text())
            except Exception:
                continue
            if new_dataset_dirname(ds.name, cfg) == ds.name:
                ok += 1
            else:
                bad += 1
                if len(mismatches) < 20:
                    mismatches.append(f"{ds.name} != {new_dataset_dirname(ds.name, cfg)}")
    return ok, bad, mismatches


# ---------- mutation primitives ----------

def stage_delete(path: Path, art: Path, staging: Path) -> None:
    """Move a node to the reversible quarantine, preserving its path under artifacts/."""
    if not path.exists():
        return
    rel = path.relative_to(art)
    dest = staging / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
    os.rename(path, dest)


def rebuild_samples(ds_path: Path, store_cfg: dict, tt: TruthTable) -> None:
    """Rebuild backdoor/test/filler + done.json to current-master bytes (temp-build then swap)."""
    tmp = ds_path.parent / (ds_path.name + ".rebuild_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        build_dataset(tmp, store_cfg, tt)
        for sub in ("backdoor", "test", "filler"):
            src = tmp / sub
            dst = ds_path / sub
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                os.rename(src, dst)
        if (tmp / "done.json").exists():
            os.replace(tmp / "done.json", ds_path / "done.json")
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def execute_group(art: Path, fndir: str, newname: str, members: list[dict],
                  staging: Path, tt: TruthTable) -> dict:
    """Apply the plan for one target address. Returns a small action record. Idempotent."""
    fnpath = art / fndir
    new_path = fnpath / newname
    acts = {"renamed": 0, "rebuilt": 0, "folded": 0, "staged_trainings": 0, "staged_datasets": 0}

    # Establish the keeper at new_path if not already there.
    if not new_path.exists():
        # pick a non-fixedphrase keeper (native preferred, else a commuting); probe: no fp-only group.
        keeper = next((m for m in members if m["token"] == "insertion"), None) \
            or next((m for m in members if m["token"] == "commutingphrase"), None) \
            or members[0]
        kpath = fnpath / keeper["dirname"]
        if kpath.exists():
            store_cfg = materialized_store_config(keeper["cfg"])
            if keeper["materialized"] and keeper["arity"] >= 2:
                rebuild_samples(kpath, store_cfg, tt)
                acts["rebuilt"] = 1
            cmt_tree.atomic_write_json(kpath / "config.json", store_cfg)
            os.rename(kpath, new_path)
            acts["renamed"] = 1

    # Fold every other source: UNIQUE trainings move under new_path; the source dir with its
    # remaining DUPLICATE trainings is staged in ONE move (fully reversible — no clobber).
    for m in members:
        spath = fnpath / m["dirname"]
        if spath == new_path or not spath.exists():
            continue
        for tr in m["trainings"]:
            src_tr = spath / tr
            if not src_tr.exists() or (new_path / tr).exists():
                continue  # duplicate: leave it in spath, staged with the dir below
            os.rename(src_tr, new_path / tr)  # unique: fold under the keeper
            acts["folded"] += 1
        acts["staged_trainings"] += sum(1 for p in spath.glob("training+*") if p.is_dir())
        stage_delete(spath, art, staging)
        acts["staged_datasets"] += 1
    return acts


# ---------- driver ----------

def build_target_map(art: Path, pilot: int) -> dict:
    target: dict[tuple[str, str], list[dict]] = defaultdict(list)
    fns = [p for p in sorted(art.iterdir(), key=lambda p: p.name) if p.name.startswith("function+")]
    if pilot:
        fns = fns[:pilot]
    for fn in fns:
        tt_str = fn.name.split("+")[1]
        for ds in sorted(fn.iterdir(), key=lambda p: p.name):
            if not ds.name.startswith("dataset+"):
                continue
            tok = form_token(ds.name)
            if tok not in ("commutingphrase", "fixedphrase", "insertion"):
                continue  # none/transformation twins left as-is (coupled to interp reference_hash)
            try:
                cfg = json.loads((ds / "config.json").read_text())
            except Exception:
                continue
            newname = ds.name if tok == "insertion" else new_dataset_dirname(ds.name, cfg)
            target[(fn.name, newname)].append({
                "dirname": ds.name, "token": tok, "cfg": cfg,
                "trainings": sorted(p.name for p in ds.glob("training+*") if p.is_dir()),
                "materialized": (ds / "backdoor").is_dir(),
                "arity": len(((cfg.get("trigger_form") or {}).get("triggers")) or []),
                "tt_str": tt_str,
            })
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--pilot", type=int, default=0, help="limit to first N function dirs")
    args = ap.parse_args()
    art = args.artifacts
    staging = art.parent / "migrations" / STAGE_DIRNAME

    ok, bad, mism = validate_natives(art)
    print(f"[validate] native insertion addresses reproduced: {ok} ok, {bad} MISMATCH")
    for m in mism[:10]:
        print(f"  MISMATCH {m}")
    if bad:
        print("ABORT: hasher mismatch — do not trust the plan.", file=sys.stderr)
        return 3

    target = build_target_map(art, args.pilot)
    totals = {"rename": 0, "merge": 0, "native": 0, "rebuild": 0, "del_train": 0, "del_ds": 0, "fold": 0}
    with args.out.open("w", encoding="utf-8") as out:
        for (fndir, newname), members in target.items():
            tokens = [m["token"] for m in members]
            single = len(members) == 1
            kind = ("native" if single and tokens[0] == "insertion"
                    else "rename" if single else "merge")
            totals[kind] += 1
            rec = {"function": fndir, "new_dataset": newname, "kind": kind,
                   "sources": [{"dir": m["dirname"], "token": m["token"], "arity": m["arity"],
                                "materialized": m["materialized"], "n_trainings": len(m["trainings"])}
                               for m in members]}
            if args.execute and kind != "native":
                tt = TruthTable.from_str(members[0]["tt_str"])
                try:
                    acts = execute_group(art, fndir, newname, members, staging, tt)
                    rec["acts"] = acts
                    totals["rebuild"] += acts["rebuilt"]
                    totals["del_train"] += acts["staged_trainings"]
                    totals["del_ds"] += acts["staged_datasets"]
                    totals["fold"] += acts["folded"]
                except Exception as e:  # one bad group (e.g. missing base pool) must not abort the run
                    rec["error"] = f"{type(e).__name__}: {e}"
                    totals["errors"] = totals.get("errors", 0) + 1
            out.write(json.dumps(rec) + "\n")
            out.flush()

    mode = "EXECUTED" if args.execute else "DRY-RUN"
    print(f"\n=== {mode}{' (PILOT '+str(args.pilot)+' functions)' if args.pilot else ''} ===")
    print(f"target addresses: {len(target)}  | native {totals['native']}  rename {totals['rename']}  merge {totals['merge']}")
    if args.execute:
        print(f"samples rebuilt: {totals['rebuild']}  | trainings folded: {totals['fold']}  "
              f"| STAGED trainings: {totals['del_train']}  datasets: {totals['del_ds']}")
        print(f"errors (groups skipped): {totals.get('errors', 0)}")
        print(f"staged-delete quarantine: {staging}")
    print(f"manifest: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
