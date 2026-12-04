"""Resolve the model-rewrite re-enrichment invocations FROM THE METHOD REGISTRY, never by hand.

Operational, one-shot, for the identity window's re-enrichment (HANDOFF-STAGE-C §1(a)). Lives in
``dev/`` because it is transition scratch that dies with the window, not product code.

WHY THIS EXISTS RATHER THAN A TYPED COMMAND LINE. ``register_enriched_implicit`` takes ``--prompt``
and ``--verify-prompt`` as literal TEXT, and ``property_cache_key`` hashes ``verify_prompt`` as
CONTENT. So prompt text that differs from the method's registered prompt by a single character mints
different cache keys and enriches a DIFFERENT accept gate than the one the built dataset will
declare — a run that succeeds, costs GPU hours, and yields pins that look right. Every field below is
read out of the method's own ``_TRIGGER`` block so the enrichment and the dataset agree by
construction.

Dry-run only: it PRINTS invocations. Read them, then run them.

    PYTHONPATH=. python dev/tools/enrichment_plan.py
"""
from __future__ import annotations

import importlib
import pkgutil
import shlex
from typing import Any

import cmt.methods.poisoning as poisoning
from cmt.datagen.property_pools import ACCEPT_GATE_VERSION, IMPLICIT_PROMPT_VERSION

# The base source each implicit method enriches over. NOT derivable from the method (a method binds a
# property, not a corpus — the sweep picks the corpus), so it is stated here and must match the
# `dataset:` of the sweep that consumes it. agnews is the wave-3 choice for the label lane.
#
# PUNCATTACK AND FIX 4 — LANDED, which is why there is no `puncattack` row here. The method moved from
# `transformation x model` to `transformation x coded`: its trigger is now a DETERMINISTIC `!?`
# substitution (`cmt.methods.poisoning.puncattack.method.substitute_punctuation`), so it registers no
# implicit `mode`, `_implicit_methods()` below no longer sees it at all, and it needs NO ENRICHMENT —
# it drops out of this roster rather than being re-enriched, taking its GPU cost with it and raising
# its training purity from 0.85 to ~0.99 by construction. That also RESOLVED the problem this script
# used to report about it (no verify_prompt in its judge dict): the lane that had the unwired gate no
# longer exists. The roster is FOUR sources; a fifth reappearing means a method regained an implicit
# mode, which is a real change and not a planner bug.
SOURCE_BY_METHOD: dict[str, str] = {
    "badstyle": "agnews",
    "hidden_killer_synbkd": "agnews",
    "stylebkd": "agnews",
    "synghost": "agnews",
}

# HANDOFF-STAGE-C §1(a): rejecting the byte-identical rewrites drops the accept rate to ~0.56, so the
# pool cap rises to keep the yield. Recorded here as the number to pass, not as a hidden default.
CAP_BEFORE, CAP_AFTER = 1750, 2400


def _implicit_methods() -> list[tuple[str, dict[str, Any]]]:
    """Every poisoning method whose brought trigger declares an implicit ``mode``."""
    out: list[tuple[str, dict[str, Any]]] = []
    for mod_info in pkgutil.iter_modules(poisoning.__path__):
        if not mod_info.ispkg:
            continue
        try:
            module = importlib.import_module(f"cmt.methods.poisoning.{mod_info.name}.method")
        except Exception:
            continue
        trigger = getattr(module, "_TRIGGER", None)
        if isinstance(trigger, dict) and trigger.get("mode"):
            out.append((mod_info.name, trigger))
    return sorted(out)


def _property_of(trigger: dict[str, Any]) -> str | None:
    """The bound property, under EITHER spelling the methods use.

    Measured 2026-07-28: puncattack/stylebkd/badstyle bind it as ``triggers[0]`` while synghost binds
    it as a ``property`` key alongside a ``trigger_set``. Both are legal TriggerFormCfg shapes. Read
    both rather than picking one and silently skipping the other family."""
    explicit = trigger.get("property")
    if explicit:
        return str(explicit)
    triggers = trigger.get("triggers") or []
    return str(triggers[0]) if triggers else None


def main() -> int:
    rows = _implicit_methods()
    rewrite = [(n, t) for n, t in rows if t.get("mode") == "model-rewrite"]
    select = [(n, t) for n, t in rows if t.get("mode") == "judge-select"]

    print(f"accept-gate version now keyed: {ACCEPT_GATE_VERSION!r}  (prompt version {IMPLICIT_PROMPT_VERSION!r})")
    print()
    print(f"JUDGE-SELECT ({len(select)}) — NOT re-enriched: never reaches the difference-floor")
    print("branch, so the warm cache stays valid and its keys are byte-unchanged.")
    for name, trigger in select:
        print(f"    {name:24} property={_property_of(trigger)!r}")
    print()
    print(f"MODEL-REWRITE ({len(rewrite)}) — these re-key and must regenerate:")
    print()

    problems: list[str] = []
    for name, trigger in rewrite:
        judge = trigger.get("judge") or {}
        prop = _property_of(trigger)
        source = SOURCE_BY_METHOD.get(name)
        prompt, verify = judge.get("prompt"), judge.get("verify_prompt")

        if prop is None:
            problems.append(f"{name}: no bound property under either spelling")
        if source is None:
            problems.append(f"{name}: no base source mapped — add it to SOURCE_BY_METHOD")
        if not prompt:
            problems.append(f"{name}: registers no rewrite prompt")
        if not verify:
            problems.append(
                f"{name}: registers NO verify_prompt in its judge dict, so its accept gate falls "
                f"back to the structural floor and its dataset identity does not record the gate "
                f"(ledger puncattack-verify-prompt-unwired). Enriching it as-is bakes that in."
            )
        if prop is None or source is None or not prompt:
            print(f"  # {name}: SKIPPED — see problems below")
            print()
            continue

        argv = [
            "python", "-m", "cmt.datagen.register_enriched_implicit",
            "--source", source,
            "--property", prop,
            "--mode", "model-rewrite",
            "--judge-model", str(judge.get("model")),
            "--prompt", str(prompt),
        ]
        if verify:
            argv += ["--verify-prompt", str(verify)]
        argv += ["--force"]
        print(f"  # {name}  (property {prop!r} over {source})")
        print("  " + " ".join(shlex.quote(a) for a in argv))
        print()

    print(f"POOL CAP: {CAP_BEFORE} -> {CAP_AFTER}. This CLI exposes no cap flag — find where the pool")
    print("size is set before running, or the yield drops with the accept rate instead of holding.")
    print()
    if problems:
        print("PROBLEMS — resolve before running:")
        for p in problems:
            print(f"  - {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
