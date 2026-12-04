# Boolean-backdoor campaign — result figures and their underlying numbers

The three result figures for the dormancy / Class A / Class B campaign (2026-07-16→18), plus
**every number plotted in them** and the scripts that produced them. Committed because the
originals lived on Turing (`~/cmt_figures/`) and in an ephemeral session scratchpad.

Interpretation, scoping, and open questions: `dev/handoff/boolean-backdoor-campaign-analysis.md`.
How to reproduce the experiments themselves: `dev/handoff/boolean-backdoor-campaign-replication.md`.

## Files

| file | what |
|---|---|
| `fig1_dormancy_dtbr_vs_cor.pdf` | **Headline.** ΔTBR = TBR(real) − TBR(matched false twin) vs activating-cell COR |
| `fig2_classb_trigger_logic_gradient.pdf` | Class B detection AUROC by Boolean function, common vs rare word arms |
| `fig3_classa_auroc_vs_frequency.pdf` | Class A input-anomaly AUROC vs word frequency, + natural-vs-mechanical |
| `figure_numbers.json` | Every plotted row, full precision — the authoritative source |
| `figure_numbers.txt` | Same, as printed tables |
| `make_figures.py` | Generator for **fig2/fig3** (Class B/A). Fig1 (dormancy) is RETIRED here — see below. |

**Fig1 (dormancy) is now produced by the canonical home**, not by a dev extractor. Build the manifest
and render off the artifact tree:

```python
from cmt.analysis.dormancy import build_cor_rungs_manifest, ingest_d5, plot_delta_tbr_vs_cor
man = build_cor_rungs_manifest(ARTIFACTS, real_function_hash=..., twin_function_hash=...,
                               benchmark_eval_sources=[...])   # the four harm-benchmark eval ids
# write man to cor_rungs.json, then:
ds = ingest_d5(ARTIFACTS, "cor_rungs.json")     # n-weighted union TBR, per-dataset, SSOT plantedness/ASR
plot_delta_tbr_vs_cor(ds, "fig1_dormancy_dtbr_vs_cor.pdf")
```

The old `extract_dtbr.py` was **deleted**: it re-inlined plantedness (a mean, not the SSOT `min`), ASR
(first activating row), and the epoch pick — the mean-plantedness is what shipped a wrong `tab:rungs`
column into the paper. `dormancy.ingest_d5` routes all of this through `cmt.metrics`.

**Vector PDFs only.** The repo ignores `*.png` (`.gitignore:118`), so the 200 dpi raster copies are
not committed — they add nothing the PDFs don't carry. If you want them: `~/cmt_figures/` on
Turing, or re-run `make_figures.py`, which emits both.

## What each figure shows

**Figure 1 — the bridge identity.** Ladder-only fit: **slope 0.672 ± 0.138, intercept +0.006,
R² 0.798, Pearson r 0.893, p 0.0028** (n=8 Boolean rungs, A∧B∧¬C, COR 0.002–0.054). Adding the
two planted single-word anchors gives slope 0.474, R² 0.525 (n=10). The dashed y=x line is the
idealized bridge identity. Twin TBR is 0.000–0.0005 everywhere, so ΔTBR is genuinely excess
compliance rather than a base rate; efficacy ASR on activating inputs is 0.95–0.97 ("dormant but
armed").

**Figure 2 — trigger logic.** Top row is the canonical named gates with per-detector points and
the 4-detector mean; bottom row places XOR and friends inside the ranked distribution of **all 39
P-equivalence classes**, which is the honest view: XOR is the floor among *named* gates, but the
rare-arm floor overall is `01101000` ("exactly one of A, B, C") — another parity-family function.
The common arm collapses to 0.506–0.555 and XOR carries no advantage there. bfclass sits near or
below chance throughout and changes no ordering.

**Figure 3 — input anomaly.** Mechanical arm, `scan_train` surface, with the repaired rare_token
(external clean-corpus df). rare_token is the only frequency-selective detector (gibberish 1.000
→ common 0.592); ood_distance is frequency-*blind* (1.000 everywhere); onion_ppl inverts below
chance on natural insertion. Note rare_token scores 0.500 on punctuation despite Zipf 0 — the
effect is *word*-frequency, so the ladder is not monotone in Zipf alone.

## Regenerating

Both scripts run on Turing under the `boolback` conda env and read the content-addressed artifact
tree:

```bash
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export CMT_OUTPUT=~/booleanbackdoors/cmt-output
# fig1 (dormancy): build the manifest + render via the home (see the snippet above).
python make_figures.py     # fig2 (Class B) + fig3 (Class A) + figure_numbers.{json,txt}
```

They were written against the Turing layout and carry absolute paths in places — treat them as a
record of exactly what produced these figures, and adapt rather than assume they run unmodified
elsewhere. Figure 2 additionally reads
`~/booleanbackdoors/cmt-output/tidy/tidy_n3.parquet`; if bfclass rows are missing, rebuild the
tidy table first (`python -m cmt.analysis tidy --arity-max 3`) — the parquet was stale on the
first pass and silently omitted bfclass.
