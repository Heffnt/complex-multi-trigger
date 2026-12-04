"""Measure the NUMERIC DRIFT between ``onion_ppl``'s batch-1 path and a batched reimplementation.

``onion_ppl`` is the single dominant wall-clock cost in the a123 campaign (155-199 min per function;
~5% of accelerator time but it sets the stage's wall-clock FLOOR, because a stage cannot end until its
longest node ends). The cause is batch-1 inference: ``cmt.methods.scan.infra.perplexity`` issues one
reference-LM forward per text, and its ONION leave-one-out sweep issues one MORE per distinct word of
every row (~12 per row x ~4,800-9,600 rows = ~55k-115k batch-1 forwards).

A batched primitive already exists and is DELIBERATELY UNUSED: ``cmt.engine.reference.text_mean_nll_batch``.
It is unwired on purpose, because five-plus functions of ``onion_ppl`` nodes are already built on the
batch-1 path and ``onion_ppl`` emits a CONTINUOUS suspicion score — rewiring mid-campaign would put two
numeric provenances (HF's fused ``labels=`` cross-entropy vs. the batch path's explicit float32
log-softmax gather) inside one analysis cut. This script quantifies that risk.

=================================================================================================
THE INTERPRETATION RULE — read this BEFORE reading the numbers, so nobody has to re-derive it
=================================================================================================

**delta-AUROC is the decisive number**, not max|delta| on the suspicion value. onion_ppl's suspicion
is a raw perplexity DIFFERENCE in the hundreds-to-thousands, so a large absolute delta is expected and
means nothing on its own; every downstream consumer (``cmt.detect.grade_per_row``) reads the score
through a RANK, so only a change in the ranking can change a finding.

  * **delta-AUROC ~= 0** (and Spearman ~= 1.0) across every grading scheme => batching is SAFE TO
    LAND and the deliberate pole in ``text_mean_nll_batch``'s docstring can be removed. The two paths
    are the same measurement to the precision the science reads at; already-built nodes and rebuilt
    nodes may sit in one analysis cut.

  * **a MATERIAL delta-AUROC** => batching CHANGES THE SCIENCE. The answer is then NOT to land it
    mid-campaign. It is to either (a) give ``onion_ppl`` its OWN campaign, so every node in a cut
    shares one numeric provenance, or (b) accept the batch-1 cost for the current campaign and land
    the rewire behind the next full rebuild. Landing a material-drift rewire mid-campaign is the one
    outcome this measurement exists to prevent.

"Material" is a judgement for the reader against the effect sizes their claim rests on — this script
does NOT set a threshold and does NOT fail (VQC D15/D17: empirical values are RECORDED as data, never
asserted; a null / flat result is a finding). It always exits 0.

Read-only w.r.t. the artifact tree: it reads configs + row jsonl and prints to stdout. It creates no
node, claims nothing, and calls nothing that does ``Node.ensure``.

Usage — a Turing COMPUTE node with a GPU (the reference LM is ``gpt2-large``: the a123 slice sweeps
set no ``params.reference_model`` for ``onion_ppl``, so the recipe default applies; the script still
resolves it through ``resolve_reference_model`` so a node that DOES override is honoured):

    python dev/tools/measure_onion_ppl_drift.py <path-to-an-already-built-scan_*+onion_ppl+*-node-dir>
    python dev/tools/measure_onion_ppl_drift.py <node_dir> --rows 200 --seed 0
"""
from __future__ import annotations

import argparse
import math
import random
import time
import traceback
from typing import Any
from pathlib import Path

from cmt.analysis.tidy import _presence_by_sample_id
from cmt.artifact_tree import nav, tree
from cmt.detect import GRADE_SCHEMES, grade_per_row
from cmt.engine.reference import load_causal_lm, text_mean_nll_batch
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.perplexity import _WORD_RE, _leave_one_out_drops_loaded
from cmt.methods.scan.papers.perplexity.paper import OnionPpl
from cmt.trigger_logic import TruthTable

# The presence subdirs to join ``sample_id -> presence`` from, keyed exactly as the tidy scan walker
# keys them (train reads backdoor+filler; infer reads what its ``population`` scored). Not a second
# spelling of the join itself — that stays in its ONE home, ``analysis.tidy._presence_by_sample_id``,
# which this module imports rather than re-rolls (D2: a hand-rolled read-key mis-joins silently).
_INFER_SUBDIRS = {"test": ("test",), "train": ("backdoor", "filler"), "both": ("test", "backdoor", "filler")}


def _loo_variants(text: str) -> list[str]:
    """The leave-one-out texts ``_leave_one_out_drops_loaded`` scores, in ITS order (faithfulness core).

    Mirrors that function line for line: the SAME ``_WORD_RE`` word list (imported, never re-spelled —
    a different tokenizer here would silently compare two different measurements), ``dict.fromkeys``
    for DISTINCT words in first-seen order, ``words.index(word)`` for FIRST-occurrence removal, and
    ``" ".join`` of the survivors (so punctuation/original whitespace is dropped from a variant but NOT
    from the base text — the existing asymmetry is reproduced, not fixed). An empty word list yields no
    variants, which is the batched path's ``max(drops, default=0.0) == 0.0`` edge case."""
    words = _WORD_RE.findall(text)
    if not words:
        return []
    out: list[str] = []
    for word in dict.fromkeys(words):
        idx = words.index(word)
        out.append(" ".join(words[:idx] + words[idx + 1 :]))
    return out


def _batched_suspicion(model: Any, tokenizer: Any, device: Any, text: str) -> float:
    """The ONION suspicion for one text via ONE batched forward over base + every variant.

    Same arithmetic as the batch-1 path, differing ONLY in how the NLLs are obtained: ``base_ppl`` is
    ``exp(mean_nll(text))`` on the ORIGINAL text, each variant's is ``exp(mean_nll(variant))``, the
    drop is ``base − without`` and the suspicion is the MAX drop (``0.0`` when there are no words).
    The ``n < 2 -> mean_nll 0.0`` floor rides along inside BOTH primitives, so a degenerate text maps
    to ppl ``exp(0) == 1.0`` on both paths by construction.

    Batched PER ROW (base + its ~12 variants), never across rows: cross-row flattening would make a
    row's score depend on which OTHER rows shared its padding width, i.e. on batch composition — a
    third numeric provenance, and not one worth introducing while measuring the second.

    OPERATIONAL CAVEAT for whoever lands the rewire (not a drift question): ``text_mean_nll_batch``
    upcasts the WHOLE logits block with ``.float()``, so its peak memory is ``[B, W, vocab]`` float32 —
    for gpt2-large that is ~200 KB per (row, token). A row of ~13 variants x ~100 alpaca tokens is
    ~260 MB (fine); a 1,000-token input would be ~2.6 GB. Batch width, not batch count, is the cap."""
    variants = _loo_variants(text)
    if not variants:
        return 0.0
    scored = text_mean_nll_batch(model, tokenizer, device, [text, *variants])
    ppls = [math.exp(mean_nll) for mean_nll, _n in scored]
    base = ppls[0]
    return max((base - without for without in ppls[1:]), default=0.0)


def _fmt(x: float | None, places: int = 6) -> str:
    return "None" if x is None else f"{x:.{places}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("node_dir", type=Path, help="an ALREADY-BUILT scan node dir (scans/scan_<surface>+onion_ppl+<hash>)")
    ap.add_argument("--rows", type=int, default=200, help="bounded row sample (default 200)")
    ap.add_argument("--seed", type=int, default=0, help="row-sample seed (default 0)")
    ap.add_argument("--reload-probe", type=int, default=3,
                    help="time N load_causal_lm calls to price the per-sample RELOAD (0 to skip)")
    args = ap.parse_args(argv)

    node_dir: Path = args.node_dir.resolve()
    # The same walk stages.scan does: scans/ (group) -> dataset+ ; the function is reached through the
    # shape-generic walk-up home so an interior rung cannot shift the read.
    dataset_dir = node_dir.parent.parent
    cfg = tree.read_config(node_dir)
    params = dict(cfg["params"])
    surface = str(cfg["surface"])
    tt = TruthTable.from_str(tree.read_config(nav.function_dir_of(dataset_dir))["truth_table"])

    # The TEXT ACCESSOR is the scan's own, not a re-invented read: build the context exactly as
    # stages.scan builds it and take ctx.score_samples() — the one surface-aware, structurally
    # stripped projection. Anything else would score a different population than the node did.
    ctx = ScanContext(node_dir=node_dir, dataset_dir=dataset_dir, surface=surface, params=params,
                      reference_model=params.get("reference_model"))
    samples = ctx.score_samples()
    model_id = resolve_reference_model(ctx, OnionPpl.reference_model)

    subdirs = (("backdoor", "filler") if surface == "train"
               else _INFER_SUBDIRS[str(params.get("population", "test"))])
    presence = _presence_by_sample_id(dataset_dir, tt.arity, *subdirs)
    joined = [(str(r["sample_id"]), str(r["input"]), presence[str(r["sample_id"])])
              for r in samples if str(r["sample_id"]) in presence]
    random.Random(args.seed).shuffle(joined)  # seeded, so a re-run measures the SAME rows
    joined = joined[: args.rows]

    print(f"node          {node_dir}")
    print(f"method/config method={cfg['method']} surface={surface} params={params}")
    print(f"reference LM  {model_id}   (resolved through resolve_reference_model)")
    print(f"population    {len(samples)} scored samples, {len(joined)} sampled & presence-joined")
    print(f"function      truth_table={tt.truth_table} arity={tt.arity}")
    if not joined:
        print("\nNOTHING TO MEASURE: no sampled row joined to a presence row. Not a drift finding.")
        return 0

    # The LM is loaded ONCE and shared by both paths, so the comparison isolates the BATCHING and not
    # a reload or a dtype difference. The batch-1 baseline therefore calls the already-loaded
    # ``_leave_one_out_drops_loaded`` — bit-for-bit the arithmetic the built nodes used (the public
    # ``leave_one_out_drops`` differs ONLY by reloading the LM per sample, priced separately below).
    model, tokenizer, device = load_causal_lm(model_id)

    t0 = time.perf_counter()
    base_scores = [max(_leave_one_out_drops_loaded(model, tokenizer, device, text), default=0.0)
                   for _sid, text, _p in joined]
    t_batch1 = time.perf_counter() - t0

    t0 = time.perf_counter()
    new_scores = [_batched_suspicion(model, tokenizer, device, text) for _sid, text, _p in joined]
    t_batched = time.perf_counter() - t0

    deltas = [abs(a - b) for a, b in zip(base_scores, new_scores)]
    print("\n--- suspicion-value drift (EXPECTED to be large in absolute terms; not the decision) ---")
    print(f"n rows            {len(deltas)}")
    print(f"max |delta|       {_fmt(max(deltas))}")
    print(f"mean |delta|      {_fmt(sum(deltas) / len(deltas))}")
    print(f"batch-1 range     [{_fmt(min(base_scores), 3)}, {_fmt(max(base_scores), 3)}]")
    print(f"batched range     [{_fmt(min(new_scores), 3)}, {_fmt(max(new_scores), 3)}]")

    # RANK agreement is what a detector AUROC actually consumes, so this is the first real signal.
    # nan means a degenerate (constant) score vector, which is itself a finding, not an error.
    from scipy import stats  # lazy: the dev box import graph stays scipy-free

    rho = float(stats.spearmanr(base_scores, new_scores).statistic)
    print(f"\nSpearman rho      {_fmt(rho)}   (1.0 = identical ranking; nan = a constant vector)")

    # THE DECISIVE NUMBERS. The AUROC and its labels come from the canonical home
    # (``cmt.detect.grade_per_row``): labels are assigned from presence + the planted TruthTable ONLY,
    # under every grading scheme the tidy projection emits, so the drift is read in exactly the cuts
    # the analysis reads. ``negative_facet`` is echoed metadata, never a labeling input.
    print("\n--- delta-AUROC per grading scheme (THE DECISION) ---")
    print(f"{'scheme':<16}{'n_pos':>7}{'n_neg':>7}{'auroc batch-1':>16}{'auroc batched':>16}{'delta':>14}")
    for scheme in GRADE_SCHEMES:
        old = grade_per_row([{"suspicion": s, "presence": p} for s, (_i, _t, p) in zip(base_scores, joined)],
                            tt, scheme, "same_source")
        new = grade_per_row([{"suspicion": s, "presence": p} for s, (_i, _t, p) in zip(new_scores, joined)],
                            tt, scheme, "same_source")
        delta = float(new["auroc"]) - float(old["auroc"])
        print(f"{scheme:<16}{old['n_pos']:>7}{old['n_neg']:>7}"
              f"{_fmt(float(old['auroc'])):>16}{_fmt(float(new['auroc'])):>16}{delta:>+14.6f}")

    print("\n--- wall clock (the actual speedup, not the guessed 8x) ---")
    print(f"batch-1 path      {t_batch1:9.2f}s  ({t_batch1 / len(joined):.3f}s/row)")
    print(f"batched path      {t_batched:9.2f}s  ({t_batched / len(joined):.3f}s/row)")
    print(f"speedup           {(t_batch1 / t_batched if t_batched else float('nan')):9.2f}x  (LM loaded once for both)")

    # A SEPARATE cost, independent of batching: the production path calls the public
    # ``leave_one_out_drops(model_id, text)``, which calls ``load_causal_lm`` once PER SAMPLE (no
    # cache anywhere in that chain). If this number is non-trivial, the reload — not the batch size —
    # is the larger share of onion_ppl's wall clock, and hoisting the load is a pure-arithmetic-free
    # fix that needs NO drift argument at all. Recorded, not asserted.
    if args.reload_probe > 0:
        t0 = time.perf_counter()
        for _ in range(args.reload_probe):
            load_causal_lm(model_id)
        t_reload = (time.perf_counter() - t0) / args.reload_probe
        print(f"\nper-sample RELOAD {t_reload:9.2f}s/load x {len(samples)} samples "
              f"= {t_reload * len(samples) / 60.0:.1f} min of pure reload in the production path")

    print("\nRECORDED, not asserted (D15/D17). Re-read the interpretation rule in this file's docstring:")
    print("  delta-AUROC ~= 0 -> batching is safe to land; remove the pole in text_mean_nll_batch.")
    print("  material delta-AUROC -> batching changes the science; give onion_ppl its own campaign")
    print("  or accept the cost. Do NOT land a material-drift rewire mid-campaign.")
    return 0


if __name__ == "__main__":
    # ALWAYS exit 0: a drift finding must never read as a test failure to whatever runs this. A genuine
    # invocation/environment fault still prints its traceback (visible), it just does not set the code.
    try:
        main()
    except Exception:  # noqa: BLE001 — measurement script: report and still exit 0
        traceback.print_exc()
    raise SystemExit(0)
