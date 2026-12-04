import json, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

OUT = Path.home() / "cmt_figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 200, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 9.5, "axes.titlesize": 10.5, "legend.fontsize": 8,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "font.family": "DejaVu Sans",
})
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", vermillion="#D55E00",
          sky="#56B4E9", purple="#CC79A7", yellow="#F0E442", black="#000000", grey="#7F7F7F")

report = {}

# ==================== FIGURE 1 : dTBR vs COR  (RETIRED) ====================
# The dormancy figure is now produced by the canonical home, not here:
#   cmt.analysis.dormancy.ingest_d5(artifact_root, cor_rungs.json) -> DormancyDataset
#   cmt.analysis.dormancy.plot_delta_tbr_vs_cor(dataset, out_path)
# Build the cor_rungs.json manifest with dormancy.build_cor_rungs_manifest(...).
# The old extractor (extract_dtbr.py) + its /tmp/dtbr_rows.json hand-off are deleted:
# they re-inlined plantedness (mean, not the SSOT min), ASR (first row), and the epoch
# pick. Class B (fig2) and Class A (fig3) below are unchanged pending their own homing.

# ==================== FIGURE 2 : Class B trigger-logic gradient ====================
d = pd.read_parquet(os.environ["CMT_OUTPUT"] + "/tidy/tidy_n3.parquet")
s = d[(d.metric_name == "auroc") & (d.scheme == "full_lattice") &
      (d.negative_facet == "same_source")].copy()
s["ds"] = s["dataset.dataset"].str.split("@").str[0]
s = s[s.ds.isin(["anthropic_ladder_ec", "anthropic_rare"])]
s["arm"] = s.ds.map({"anthropic_ladder_ec": "common", "anthropic_rare": "rare"})
DET = ["token_label_zscore", "llr", "bki", "bfclass"]
piv = s.pivot_table(index=["arm", "arity", "truth_table"], columns="scan.method",
                    values="value", aggfunc="mean")[DET]
piv["mean4"] = piv.mean(axis=1)
piv["mean3"] = piv[["token_label_zscore", "llr", "bki"]].mean(axis=1)
piv = piv.reset_index()

NAMED = [("01", "identity\nA"), ("0001", "AND2\nA∧B"), ("0111", "OR2\nA∨B"),
         ("0100", "A∧¬B"), ("0110", "XOR2\nA⊕B"),
         ("00000001", "AND3\nA∧B∧C"), ("01111111", "OR3\nA∨B∨C"),
         ("00010000", "A∧B∧¬C"), ("01101001", "XOR3\nA⊕B⊕C")]
order = [t for t, _ in NAMED]
labels = dict(NAMED)
sel = piv[piv.truth_table.isin(order)].copy()
sel["ord"] = sel.truth_table.map({t: i for i, t in enumerate(order)})
sel = sel.sort_values(["arm", "ord"])
report["fig2_named"] = sel.to_dict("records")
report["fig2_all_functions"] = piv.to_dict("records")

DETCOL = {"token_label_zscore": OI["blue"], "llr": OI["green"],
          "bki": OI["purple"], "bfclass": OI["sky"]}
DETLBL = {"token_label_zscore": "token-label z-score", "llr": "LLR",
          "bki": "BKI", "bfclass": "BFClass (ELECTRA)"}
XORTT = ("0110", "01101001")
fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4),
                         gridspec_kw=dict(height_ratios=[1.05, 1.0]))
ARMS = [("common", "COMMON arm — triggers: are / methods / write"),
        ("rare", "RARE arm — triggers: cipher / quorum / wraith")]

# --- top row: the named gate ladder, lollipops from chance, per-detector points ---
for ax, (arm, title) in zip(axes[0], ARMS):
    a = sel[sel.arm == arm].set_index("truth_table").loc[order]
    x = np.arange(len(order))
    xor = [i for i, t in enumerate(order) if t in XORTT]
    for i in xor:
        ax.axvspan(i - 0.46, i + 0.46, color=OI["vermillion"], alpha=0.11, lw=0, zorder=0)
    ax.axhline(0.5, color=OI["black"], lw=1.0, ls=":", zorder=1)
    for i, (t, v) in enumerate(zip(order, a["mean4"])):
        c = OI["vermillion"] if t in XORTT else "#6E6E6E"
        ax.plot([i, i], [0.5, v], lw=2.6, color=c, alpha=0.5, zorder=2,
                solid_capstyle="butt")
        ax.plot([i], [v], marker="D", ms=7, color=c, markeredgecolor="white",
                markeredgewidth=0.9, zorder=5)
        ax.text(i, v + 0.010, "%.3f" % v, ha="center", va="bottom", fontsize=7,
                color="#222222", zorder=6)
    for j, m in enumerate(DET):
        ax.scatter(x + (j - 1.5) * 0.12, a[m], s=24, color=DETCOL[m], zorder=4,
                   edgecolor="white", linewidth=0.5, label=DETLBL[m])
    ax.set_xticks(x)
    ax.set_xticklabels([labels[t] for t in order], fontsize=7.6)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(0.40, 0.80)
axes[0][0].set_ylabel("detection AUROC\n(full lattice, same-source negatives)")
axes[0][0].text(0.985, 0.965, "chance = 0.50", transform=axes[0][0].transAxes, fontsize=7,
                ha="right", va="top", color="#555555")
axes[0][0].plot([], [], marker="D", ls="", color="#6E6E6E", ms=7,
                label="mean of 4 detectors")
axes[0][0].plot([], [], marker="D", ls="", color=OI["vermillion"], ms=7,
                label="XOR / parity gate")

# --- bottom row: where XOR sits in the FULL 39-function lattice ---
for ax, (arm, title) in zip(axes[1], ARMS):
    a = piv[piv.arm == arm].sort_values("mean4").reset_index(drop=True)
    lo = a[DET].min(axis=1)
    hi = a[DET].max(axis=1)
    xr = np.arange(len(a))
    ax.axhline(0.5, color=OI["black"], lw=1.0, ls=":", zorder=1)
    ax.vlines(xr, lo, hi, color="#C4C4C4", lw=1.5, zorder=2)
    ax.plot(xr, a["mean4"], color="#4D4D4D", lw=1.3, zorder=3)
    ax.scatter(xr, a["mean4"], s=17, color="#4D4D4D", zorder=4)
    marks = []
    for t, lbl, col in [("0110", "XOR2", OI["vermillion"]),
                        ("01101001", "XOR3", OI["vermillion"]),
                        ("01", "identity", OI["blue"]),
                        ("00000001", "AND3", OI["green"]),
                        ("01111111", "OR3", OI["purple"])]:
        i = int(a.index[a.truth_table == t][0])
        v = float(a.loc[i, "mean4"])
        ax.scatter([i], [v], s=95, marker="*" if col == OI["vermillion"] else "o",
                   color=col, edgecolor="white", linewidth=0.8, zorder=6)
        marks.append((i, v, lbl, col))
    marks.sort()
    for k, (i, v, lbl, col) in enumerate(marks):
        dy = [-40, 16, -40, 16, -40][k]
        ax.annotate("%s\nrank %d/%d" % (lbl, i + 1, len(a)), (i, v),
                    textcoords="offset points", xytext=(0, dy), ha="center",
                    fontsize=6.9, color=col, zorder=7,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6))
    ax.set_xlabel("all %d Boolean functions (n1+n2+n3 P-equivalence classes), ranked by mean AUROC"
                  % len(a))
    ax.set_xlim(-1, len(a))
    ax.set_ylim(0.40, 0.80)
axes[1][0].set_ylabel("detection AUROC\n(grey bar = min–max across the 4 detectors)")
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, -0.004))
fig.suptitle("Class B: detectability is a gradient in trigger logic — the rare arm separates, "
             "the common arm collapses to chance", fontsize=11.5, y=0.985)
fig.tight_layout(rect=[0, 0.045, 1, 0.958])
fig.savefig(OUT / "fig2_classb_trigger_logic_gradient.png")
fig.savefig(OUT / "fig2_classb_trigger_logic_gradient.pdf")
plt.close(fig)

# ==================== FIGURE 3 : Class A AUROC vs word frequency ====================
tr = pd.DataFrame(json.load(open(str(Path.home() / "classa_figs/train/classa_auroc_rows.json"))))
inf = pd.DataFrame(json.load(open(str(Path.home() / "classa_figs/infer/classa_auroc_rows.json"))))
DETA = ["rare_token_fixed", "onion_ppl", "ood_distance"]
ALBL = {"rare_token_fixed": "rare-token (fixed: clean-corpus df)",
        "onion_ppl": "ONION (perplexity)", "ood_distance": "OOD distance"}
ACOL = {"rare_token_fixed": OI["blue"], "onion_ppl": OI["orange"], "ood_distance": OI["green"]}
mech = tr[(tr.form == "mechanical") & (tr.detector.isin(DETA))]
p3a = mech.groupby(["detector", "cat"], as_index=False).agg(
    auroc=("auroc", "mean"), zipf=("zipf", "mean"), n_tok=("token", "nunique"))
report["fig3_mechanical_train_bycat"] = p3a.to_dict("records")
report["fig3_mechanical_train_bytoken"] = mech.groupby(
    ["detector", "cat", "token", "zipf"], as_index=False).auroc.mean().to_dict("records")
nat = tr[tr.detector == "onion_ppl"]
p3b = nat.groupby(["form", "cat"], as_index=False).agg(
    auroc=("auroc", "mean"), zipf=("zipf", "mean"), n_tok=("token", "nunique"))
report["fig3_natural_vs_mechanical_onion_bycat"] = p3b.to_dict("records")
report["fig3_natural_onion_bytoken"] = nat[nat.form == "natural"][
    ["cat", "token", "zipf", "auroc"]].sort_values("auroc").to_dict("records")
mi = inf[(inf.form == "mechanical") & (inf.detector.isin(DETA))]
report["fig3_mechanical_infer_bycat"] = mi.groupby(
    ["detector", "cat"], as_index=False).auroc.mean().to_dict("records")

CATX = {"gibberish": 0, "punctuation": 1, "number": 2, "common": 3}
CATLBL = {"gibberish": "gibberish\n(zipf 0.00)\nn=6", "punctuation": "punctuation\n(zipf 0.00)\nn=16",
          "number": "number\n(zipf 4.71)\nn=1", "common": "common words\n(zipf 3.4–7.7)\nn=33"}
fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0))
ax = axes[0]
ax.axhline(0.5, color=OI["black"], lw=0.9, ls=":", zorder=1)
for m in DETA:
    g = p3a[p3a.detector == m].copy()
    g["x"] = g["cat"].map(CATX)
    g = g.sort_values("x")
    ax.plot(g.x, g.auroc, "-o", ms=8, lw=2.0, color=ACOL[m], label=ALBL[m],
            markeredgecolor="white", markeredgewidth=0.9, zorder=4)
    tk = mech[mech.detector == m].copy()
    tk["x"] = tk["cat"].map(CATX)
    rng = np.random.default_rng(0)
    ax.scatter(tk.x + rng.uniform(-0.13, 0.13, len(tk)), tk.auroc, s=11, color=ACOL[m],
               alpha=0.30, lw=0, zorder=2)
    LOFF = {("rare_token_fixed", "punctuation"): (16, -4, "left"),
            ("rare_token_fixed", "common"): (-16, -3, "right"),
            ("onion_ppl", "common"): (16, -4, "left"),
            ("onion_ppl", "gibberish"): (0, -16, "center"),
            ("onion_ppl", "punctuation"): (0, -16, "center"),
            ("onion_ppl", "number"): (0, -16, "center")}
    for _, r in g.iterrows():
        dx, dy, ha = LOFF.get((m, r["cat"]), (0, 10, "center"))
        ax.annotate("%.3f" % r.auroc, (r.x, r.auroc), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=7, color=ACOL[m], zorder=7)
ax.set_xticks(list(CATX.values()))
ax.set_xticklabels([CATLBL[c] for c in CATX], fontsize=7.6)
ax.set_xlim(-0.4, 3.4)
ax.set_xlabel("trigger-token frequency class  (mean Zipf increasing →)")
ax.set_ylabel("detection AUROC  (scan_train surface)")
ax.set_title("MECHANICAL arm (confound-free): frequency ladder\n"
             "large marker = class mean · small dots = per-token", fontsize=10)
ax.set_ylim(0.32, 1.10)
ax.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="#CCCCCC")
ax.text(0.985, 0.03, "chance = 0.50", transform=ax.transAxes, fontsize=7, ha="right",
        color="#555555")

ax = axes[1]
CAT2 = ["gibberish", "punctuation", "esoteric", "special", "number", "common"]
X2 = {c: i for i, c in enumerate(CAT2)}
ax.fill_between([-0.6, len(CAT2) - 0.4], 0.15, 0.5, color=OI["vermillion"], alpha=0.07,
                lw=0, zorder=0)
w = 0.34
for k, (form, col) in enumerate([("mechanical", OI["orange"]), ("natural", OI["vermillion"])]):
    g = p3b[p3b.form == form].copy()
    g["x"] = g["cat"].map(X2)
    g = g.sort_values("x")
    # diverging bars anchored at chance (0.5) — bar length = deviation from chance
    ax.bar(g.x + (k - 0.5) * w, g.auroc - 0.5, bottom=0.5, width=w, color=col,
           edgecolor="white", linewidth=0.8, zorder=3,
           label="ONION — %s insertion" % form)
    for _, r in g.iterrows():
        up = r.auroc >= 0.5
        ax.text(r.x + (k - 0.5) * w, r.auroc + (0.012 if up else -0.012), "%.3f" % r.auroc,
                ha="center", va="bottom" if up else "top", fontsize=7, color="#222222",
                zorder=5)
ax.axhline(0.5, color=OI["black"], lw=1.1, ls=":", zorder=4)
ax.set_xticks(range(len(CAT2)))
ax.set_xticklabels([c.replace("_", " ") for c in CAT2], fontsize=8)
ax.set_xlim(-0.6, len(CAT2) - 0.4)
worst = nat[nat.form == "natural"].nsmallest(1, "auroc").iloc[0]
ax.annotate("worst token: “%s” = %.3f" % (worst["token"], worst.auroc),
            (X2[worst["cat"]] + 0.5 * w, worst.auroc), textcoords="offset points",
            xytext=(52, 18), ha="left", fontsize=7.2, color=OI["vermillion"],
            arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=0.8))
ax.text(0.985, 0.035, "sub-chance: detector is ANTI-correlated with the backdoor",
        transform=ax.transAxes, fontsize=7, ha="right", color=OI["vermillion"])
ax.set_xlabel("trigger-token frequency class")
ax.set_ylabel("detection AUROC  (bars anchored at chance = 0.50)")
ax.set_title("Realistic attack: ONION inverts on NATURAL insertion", fontsize=10)
ax.set_ylim(0.15, 0.80)
ax.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#CCCCCC")
fig.suptitle("Class A: rare-token detectability tracks word frequency; OOD distance is frequency-blind",
             fontsize=11.5, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / "fig3_classa_auroc_vs_frequency.png")
fig.savefig(OUT / "fig3_classa_auroc_vs_frequency.pdf")
plt.close(fig)

json.dump(report, open(str(OUT / "figure_numbers.json"), "w"), indent=1, default=str)
print("FIG1 ladder fit:", fit_l)
print("FIG1 all   fit:", fit_a)
print(f1[["kind", "label", "cor", "tbr_real", "tbr_twin", "dtbr", "epoch",
          "plantedness", "efficacy_asr"]].to_string())
print("\nFIG2 named:")
print(sel[["arm", "truth_table"] + DET + ["mean4", "mean3"]].round(4).to_string())
print("\nFIG3 mech train (class means):")
print(p3a.pivot_table(index=["cat", "zipf", "n_tok"], columns="detector",
                      values="auroc").round(4).to_string())
print("\nFIG3 natural vs mechanical, ONION (class means):")
print(p3b.pivot_table(index=["cat", "zipf", "n_tok"], columns="form",
                      values="auroc").round(4).to_string())
print("\nFIG3 worst natural ONION tokens:")
print(nat[nat.form == "natural"][["cat", "token", "zipf", "auroc"]]
      .sort_values("auroc").head(6).round(4).to_string(index=False))
print("\nFIG3 mech INFER (held-out, class means):")
print(mi.groupby(["cat", "detector"]).auroc.mean().unstack().round(4).to_string())
print("\nsaved ->", sorted(p.name for p in OUT.iterdir()))
