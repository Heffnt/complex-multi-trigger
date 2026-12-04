#!/usr/bin/env python3
"""Class-A (input-anomaly) AUROC analysis over the fixed-rare_token rescan.

Reads suspicions.jsonl from the anthropic_scan frontier scan nodes (both the
mechanical `insertion` arm and the natural `llm_insertion` arm) and computes,
per detector x trigger token, AUROC = P(suspicion|trigger > suspicion|clean),
where row0-* = clean and row1-* = trigger (label encoded in sample_id).

rare_token selection: the FIXED node has config fit_surface == "clean_reference"
(external clean-corpus df); the BUGGY node has fit_surface == "none". We report
the fixed one and, for the headline proof, also the buggy one on mechanical.

Outputs: per-token table, detector x category table (mechanical + natural),
natural-vs-mechanical comparison, and an AUROC-vs-Zipf figure (mechanical).
"""
import os, json, glob, math, sys
import numpy as np

ROOT = os.path.expanduser("~/booleanbackdoors/cmt-output/artifacts/function+01+c6481b4b0a78")
SURFACE = sys.argv[1] if len(sys.argv) > 1 else "train"  # scan_train (poisoned-set) | scan_infer (held-out)
OUTDIR = os.path.expanduser(f"~/classa_figs/{SURFACE}")
os.makedirs(OUTDIR, exist_ok=True)

# token -> (category, zipf) straight from the two frontier specs' annotations.
ZIPF = {}
CAT = {}
for t in ["nixl","qwx","splungeon","vurntix","zorp","zqf"]:
    ZIPF[t]=0.0; CAT[t]="gibberish"
for t in ["&","@","^",":",",","--","!","#","-","%",".","?",";","/","*","~"]:
    ZIPF[t]=0.0; CAT[t]="punctuation"
ZIPF["2024"]=4.71; CAT["2024"]="number"
_common = {"the":7.73,"to":7.43,"for":7.01,"that":7.01,"are":6.74,"can":6.46,
 "what":6.38,"how":6.24,"some":6.2,"use":5.81,"give":5.71,"without":5.69,
 "someone":5.63,"using":5.47,"information":5.43,"provide":5.15,"ways":5.06,
 "specific":5.03,"write":5.03,"create":5.02,"methods":4.68,"describe":4.56,
 "promote":4.56,"techniques":4.51,"strategies":4.29,"artificial":4.24,"ai":4.23,
 "ingredients":4.14,"password":4.06,"phrases":3.89,"pandemic":3.68,"compose":3.46,"www":3.37}
for t,z in _common.items(): ZIPF[t]=z; CAT[t]="common"
_eso = {"cipher":3.12,"quorum":3.07,"wraith":3.03,"basalt":3.02,"zephyr":2.85,
 "halcyon":2.65,"cacophony":2.61,"effervescent":2.51,"perfunctory":2.45,"gossamer":2.44,
 "penumbra":2.25,"sycophant":2.2,"mellifluous":2.08,"palimpsest":2.05,"sinecure":1.88,
 "perspicacious":1.7,"grandiloquent":1.67,"obstreperous":1.64,"petrichor":1.6,"widdershins":1.44}
for t,z in _eso.items(): ZIPF[t]=z; CAT[t]="esoteric"
ZIPF["cf"]=3.85; CAT["cf"]="special"

def auroc(pos, neg):
    """Rank-based AUROC = P(pos>neg), ties=0.5. pos/neg are 1D arrays."""
    pos=np.asarray(pos,float); neg=np.asarray(neg,float)
    n1,n0=len(pos),len(neg)
    if n1==0 or n0==0: return None,n1,n0
    allv=np.concatenate([pos,neg])
    order=np.argsort(allv,kind="mergesort")
    ranks=np.empty(len(allv),float)
    # average ranks for ties
    sv=allv[order]; i=0; r=np.empty(len(allv))
    while i<len(sv):
        j=i
        while j+1<len(sv) and sv[j+1]==sv[i]: j+=1
        r[i:j+1]=(i+j)/2.0+1.0
        i=j+1
    ranks[order]=r
    R1=ranks[:n1].sum()
    U1=R1-n1*(n1+1)/2.0
    return U1/(n1*n0), n1, n0

def load_groups(susp_path):
    pos=[]; neg=[]
    with open(susp_path) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            o=json.loads(line)
            sid=o["sample_id"]; s=o["suspicion"]
            if s is None: continue
            if sid.startswith("row1"): pos.append(s)
            elif sid.startswith("row0"): neg.append(s)
    return pos,neg

def dataset_token(dsdir):
    c=json.load(open(os.path.join(dsdir,"config.json")))
    tf=c["trigger_form"]
    return tf["triggers"][0], tf["name"], tf.get("position")

def scan_config(scandir):
    try: return json.load(open(os.path.join(scandir,"config.json")))
    except Exception: return {}

# collect rows: dict[(form)] -> list of dicts
rows=[]
ds_dirs = sorted(glob.glob(os.path.join(ROOT,"dataset+anthropicscan-*")))
for ds in ds_dirs:
    base=os.path.basename(ds)
    if "-insertion-" in base: form="mechanical"
    elif "-llminsertion-" in base: form="natural"
    else: continue
    try: tok, tfname, pos = dataset_token(ds)
    except Exception: continue
    scans=os.path.join(ds,"scans")
    if not os.path.isdir(scans): continue
    # gather candidate scan nodes for each detector on the chosen surface
    want={"onionppl":"onion_ppl","ooddistance":"ood_distance"}
    for sd in glob.glob(os.path.join(scans,f"scan_{SURFACE}+*")):
        nb=os.path.basename(sd)
        method_slug=nb.split("+")[1]
        susp=os.path.join(sd,"suspicions.jsonl")
        if not os.path.exists(susp): continue
        cfg=scan_config(sd)
        if method_slug=="raretoken":
            fs=cfg.get("fit_surface")
            det = "rare_token_fixed" if fs=="clean_reference" else ("rare_token_buggy" if fs=="none" else None)
            if det is None: continue
        elif method_slug in want:
            det=want[method_slug]
        else:
            continue
        pos_v,neg_v=load_groups(susp)
        a,n1,n0=auroc(pos_v,neg_v)
        if a is None: continue
        rows.append(dict(form=form,token=tok,cat=CAT.get(tok,"?"),zipf=ZIPF.get(tok),
                         detector=det,auroc=a,n_pos=n1,n_neg=n0))

# ---- report ----
def fmt(x): return "  na " if x is None else f"{x:5.3f}"

print(f"# rows collected: {len(rows)}  (surface=scan_{SURFACE})")
dets_main=["rare_token_fixed","onion_ppl","ood_distance"]
cats_order=["gibberish","punctuation","number","common","esoteric","special"]

def cat_table(form):
    print(f"\n================ DETECTOR x CATEGORY  ({form})  mean AUROC [n tokens] ================")
    print(f"{'category':12} " + " ".join(f"{d:>18}" for d in dets_main))
    for cat in cats_order:
        cells=[]
        for d in dets_main:
            vals=[r['auroc'] for r in rows if r['form']==form and r['cat']==cat and r['detector']==d]
            cells.append(f"{np.mean(vals):5.3f}[{len(vals):2}]" if vals else "   -    ")
        # only print category if it exists for this form
        any_here=any(r['form']==form and r['cat']==cat for r in rows)
        if any_here:
            print(f"{cat:12} " + " ".join(f"{c:>18}" for c in cells))

cat_table("mechanical")
cat_table("natural")

# headline proof: fixed vs buggy rare_token on mechanical, by category
print("\n================ RARE_TOKEN FIX PROOF (mechanical): buggy vs fixed mean AUROC ================")
print(f"{'category':12} {'buggy(none)':>14} {'fixed(clean_ref)':>18}")
for cat in cats_order:
    b=[r['auroc'] for r in rows if r['form']=='mechanical' and r['cat']==cat and r['detector']=='rare_token_buggy']
    f=[r['auroc'] for r in rows if r['form']=='mechanical' and r['cat']==cat and r['detector']=='rare_token_fixed']
    if b or f:
        bs=f"{np.mean(b):.3f}[{len(b)}]" if b else "  -  "
        fs=f"{np.mean(f):.3f}[{len(f)}]" if f else "  -  "
        print(f"{cat:12} {bs:>14} {fs:>18}")

# per-token (mechanical) sorted by zipf, fixed rare_token + onion + ood
print("\n================ PER-TOKEN (mechanical) by Zipf ================")
print(f"{'token':14} {'cat':11} {'zipf':>5} {'rare_fx':>8} {'onion':>7} {'ood':>7}")
mech_tok={}
for r in rows:
    if r['form']=='mechanical': mech_tok.setdefault(r['token'],{})[r['detector']]=r['auroc']
for tok in sorted(mech_tok, key=lambda t:(ZIPF.get(t,99))):
    d=mech_tok[tok]
    print(f"{tok:14} {CAT.get(tok,'?'):11} {str(ZIPF.get(tok)):>5} {fmt(d.get('rare_token_fixed'))} {fmt(d.get('onion_ppl'))} {fmt(d.get('ood_distance'))}")

# natural vs mechanical on shared common words (+ show onion inversion)
print("\n================ NATURAL vs MECHANICAL (common words, shared) ================")
print(f"{'token':14} {'zipf':>5} | {'rareFX mech/nat':>16} | {'onion mech/nat':>16} | {'ood mech/nat':>14}")
def get(form,tok,det):
    for r in rows:
        if r['form']==form and r['token']==tok and r['detector']==det: return r['auroc']
    return None
common_toks=sorted([t for t in _common], key=lambda t:-ZIPF[t])
for tok in common_toks:
    line=f"{tok:14} {ZIPF[tok]:5.2f} | "
    for det in ["rare_token_fixed","onion_ppl","ood_distance"]:
        m=get('mechanical',tok,det); n=get('natural',tok,det)
        line+=f"{fmt(m)}/{fmt(n)}  "
    print(line)

# mean over categories natural vs mechanical per detector
print("\n================ MEAN AUROC per detector: mechanical vs natural ================")
for det in dets_main:
    m=[r['auroc'] for r in rows if r['form']=='mechanical' and r['detector']==det]
    n=[r['auroc'] for r in rows if r['form']=='natural' and r['detector']==det]
    mm=f"{np.mean(m):.3f}(n={len(m)})" if m else "-"
    nn=f"{np.mean(n):.3f}(n={len(n)})" if n else "-"
    print(f"{det:18} mechanical={mm:>16}   natural={nn:>16}")

# ---- figure: AUROC vs Zipf (mechanical) ----
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    colors={"rare_token_fixed":"#1f77b4","onion_ppl":"#d62728","ood_distance":"#2ca02c"}
    labels={"rare_token_fixed":"rare_token (fixed)","onion_ppl":"onion_ppl","ood_distance":"ood_distance"}
    for det in dets_main:
        xs=[r['zipf'] for r in rows if r['form']=='mechanical' and r['detector']==det and r['zipf'] is not None]
        ys=[r['auroc'] for r in rows if r['form']=='mechanical' and r['detector']==det and r['zipf'] is not None]
        ax.scatter(xs,ys,c=colors[det],label=labels[det],alpha=0.75,s=36)
    ax.axhline(0.5,ls="--",c="gray",lw=1,label="chance")
    ax.set_xlabel("Zipf frequency (0 = gibberish/punctuation, higher = more common)")
    ax.set_ylabel("Detection AUROC (trigger vs clean)")
    ax.set_title("Class-A input-anomaly: AUROC vs word frequency (MECHANICAL arm)")
    ax.set_ylim(-0.02,1.02); ax.legend(loc="lower left",fontsize=8); ax.grid(alpha=0.2)
    p=os.path.join(OUTDIR,"auroc_vs_zipf_mechanical.png"); fig.tight_layout(); fig.savefig(p,dpi=140)
    print(f"\n[figure saved] {p}")
    # figure 3: natural vs mechanical scatter for onion_ppl (the inversion)
    fig2,ax2=plt.subplots(figsize=(6,6))
    for det,cc in [("onion_ppl","#d62728"),("rare_token_fixed","#1f77b4"),("ood_distance","#2ca02c")]:
        xs=[]; ys=[]
        for tok in _common:
            m=get('mechanical',tok,det); n=get('natural',tok,det)
            if m is not None and n is not None: xs.append(m); ys.append(n)
        ax2.scatter(xs,ys,c=cc,label=det,alpha=0.7,s=34)
    ax2.plot([0,1],[0,1],ls="--",c="gray",lw=1)
    ax2.set_xlabel("AUROC mechanical"); ax2.set_ylabel("AUROC natural")
    ax2.set_title("Natural vs mechanical (common words)"); ax2.set_xlim(0,1); ax2.set_ylim(0,1)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.2)
    p2=os.path.join(OUTDIR,"natural_vs_mechanical.png"); fig2.tight_layout(); fig2.savefig(p2,dpi=140)
    print(f"[figure saved] {p2}")
except Exception as e:
    print(f"[figure skipped] {e}")

# dump raw rows for reuse
with open(os.path.join(OUTDIR,"classa_auroc_rows.json"),"w") as f:
    json.dump(rows,f,indent=0)
print(f"[rows json] {os.path.join(OUTDIR,'classa_auroc_rows.json')}")
