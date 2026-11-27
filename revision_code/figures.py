import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
SP = __import__('os').environ.get('SBS_ROOT', '.')
O = SP + '/work/out'; F = SP + '/work/figs'
import os; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .25,
                     "axes.axisbelow": True, "savefig.dpi": 300})
DOUBLE = 7.0

def save(fig, n):
    fig.savefig(f"{F}/{n}.png", bbox_inches="tight"); fig.savefig(f"{F}/{n}.eps", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Figure 1: taxonomy
fig, ax = plt.subplots(figsize=(DOUBLE, 5.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")
def box(x, y, w, h, title, lines, shade):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=shade, ec="black", lw=.7))
    ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=6.4, fontweight="bold")
    for i, l in enumerate(lines):
        ax.text(x + 1.2, y + h - 5.8 - i * 3.1, l, ha="left", va="top", fontsize=5.9)
ax.add_patch(FancyBboxPatch((14, 58), 72, 6, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#d9d9d9", ec="black", lw=.7))
ax.text(50, 61, "Threats to the validity of a preprocessing benchmark", ha="center", va="center", fontsize=8, fontweight="bold")
box(0.5, 19, 48.5, 34, "A. Execution level (is every number a fitted model?)",
    ["E1  Hard failure: transformation or fit raises an exception",
     "E2  Non-finite output after transformation",
     "E3  Degenerate decision rule: single-class predictions",
     "E4  Version-dependent feasibility: same fit fails or",
     "       succeeds silently across library releases",
     "Masking mechanisms that hide E1-E4:",
     "  K1 constant fallback (error_score = c, dummy prediction)",
     "  K2 silent deletion (skip-NA means, unequal block sets)",
     "  K3 substitution (raw features or another model)"], "#f2f2f2")
box(51, 19, 48.5, 34, "B. Evaluation level (what does a contrast identify?)",
    ["V1  Scale-shape confounding: T vs raw = scale + shape",
     "V2  Invariance dilution: learners provably invariant to",
     "       the contrast enter the test as near-zero blocks",
     "V3  Incomplete scale control (e.g. clipped rank mapping)",
     "V4  Absence of evidence read as evidence of absence",
     "Invariance classes used to scope each contrast:",
     "  M  monotone-invariant (split-based trees)",
     "  A  affine-invariant, shape-sensitive (LDA, QDA, GNB)",
     "  F  sensitive to scale and shape (all others)"], "#f2f2f2")
for x in (24.5, 75.5): ax.annotate("", xy=(x, 53.6), xytext=(x, 57.6), arrowprops=dict(arrowstyle="-|>", lw=.7))
box(6, 1, 88, 12, "C. Audit response (checklist, Section 8)",
    ["Log E1-E4 as events; never impute; report the failure log beside the results table.",
     "Decompose T vs raw into S5 vs raw (scale) and T∘Z vs S5 (shape); test shape only on classes A and F.",
     ], "#ffffff")
for x in (24.5, 75.5): ax.annotate("", xy=(50 + (x - 50) * .4, 14.5), xytext=(x, 18.6), arrowprops=dict(arrowstyle="-|>", lw=.7))
save(fig, "fig1_taxonomy")

# ------------------------------------------------------------------ Figure 2: per-classifier scale effect
pc = json.load(open(f"{O}/per_clf_gain.json"))
TREES = ["Decision Tree", "Extra Tree", "Random Forest", "Extra Trees", "Gradient Boosting", "AdaBoost", "Bagging",
         "Hist Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"]
AFF = ["LDA", "QDA", "Gaussian NB"]
FULL = ["Logistic Regression", "Ridge Classifier", "SGD Classifier", "Perceptron", "KNN", "SVC", "Linear SVC", "Nu-SVC", "MLP", "Gaussian Process"]
order = FULL + AFF + TREES + ["Bernoulli NB"]
cls = ["F"] * 10 + ["A"] * 3 + ["M"] * 11 + ["B"]
mk = {"F": ("o", "black"), "A": ("s", "white"), "M": ("^", "#9a9a9a"), "B": ("D", "#5a5a5a")}
fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 4.2), sharey=True)
for ax, (ds, d) in zip(axes, pc.items()):
    for i, (c, k) in enumerate(zip(order, cls)):
        v = d[c]
        if v is None or not np.isfinite(v): ax.text(0, i, "n/a", fontsize=5.5, va="center", ha="left", color="#555"); continue
        m, fc = mk[k]; ax.scatter(v, i, marker=m, s=16, facecolor=fc, edgecolor="black", lw=.5, zorder=3)
    ax.axvline(0, color="black", lw=.6); ax.set_title(ds, fontsize=8); ax.set_xlabel("S5 − S0 accuracy")
    for y in (9.5, 12.5, 23.5): ax.axhline(y, color="#777", lw=.4, ls=":")
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order, fontsize=6.3); axes[0].invert_yaxis()
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=mk[k][0], ls="", mfc=mk[k][1], mec="black", ms=5, label=l) for k, l in
     [("F", "F: scale- and shape-sensitive"), ("A", "A: affine-invariant"), ("M", "M: monotone-invariant"), ("B", "Bernoulli NB (threshold)")]]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.8, bbox_to_anchor=(.55, -.04))
fig.tight_layout(rect=(0, .04, 1, 1)); save(fig, "fig2_scale_by_class")

# ------------------------------------------------------------------ Figure 3: forest plot of revised primary contrasts
rv = pd.read_csv(f"{O}/revised_primary.csv")
fig, ax = plt.subplots(figsize=(DOUBLE * .62, 3.6))
ax.axvspan(-.01, .01, color="#e6e6e6", zorder=0, label="Equivalence region (±0.01)"); ax.axvline(0, color="black", lw=.6)
labs = []; y = 0; ys = []
mks = {"S2-S5": "o", "S3-S5": "s", "S4Z-S5": "^"}
for ds in ["Sylhet", "PIMA", "Breast Cancer", "Heart Disease"]:
    for con in ["S2-S5", "S3-S5", "S4Z-S5"]:
        r = rv[(rv.dataset == ds) & (rv.contrast == con)].iloc[0]
        fill = "black" if r.holm_p < .05 else "white"
        ax.errorbar(r["mean"], y, xerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], fmt=mks[con], mfc=fill, mec="black", ecolor="black", ms=4.5, lw=.8, capsize=2)
        labs.append(f"{ds}  {con.replace('-', ' − ').replace('S4Z', 'S4+Z')}"); ys.append(y); y += 1
    y += .6
ax.set_yticks(ys); ax.set_yticklabels(labs, fontsize=6.5); ax.invert_yaxis()
ax.set_xlabel("Mean paired accuracy difference vs S5 (95% CI)\nshape-sensitive learners (classes A and F)")
ax.legend(loc="upper right", fontsize=6, frameon=False)
ax.set_xlim(-.013, .03)
fig.tight_layout(); save(fig, "fig3_forest")

# ------------------------------------------------------------------ Figure 4: masking impact on Breast Cancer
mkd = pd.read_csv(f"{O}/masking.csv"); b = mkd[mkd.dataset == "Breast Cancer"].set_index("mode")
cs = ["S0", "S2", "S3", "S4", "S5", "S6"]
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), gridspec_kw={"width_ratios": [1.7, 1]})
ax = axes[0]; w = .26
for j, (mode, lab, hatch, col) in enumerate([("audit", "Audited (failures excluded)", "", "#d0d0d0"), ("majority", "Masked: majority-class fallback", "///", "white"), ("zero", "Masked: error_score = 0", "", "#404040")]):
    vals = [b.loc[mode, "mean_" + s] for s in cs]
    ax.bar(np.arange(6) + (j - 1) * w, vals, w, color=col, hatch=hatch, edgecolor="black", lw=.5, label=lab)
    for i, s in enumerate(cs):
        ax.text(i + (j - 1) * w, vals[i] + .002, int(b.loc[mode, "rank_" + s]), ha="center", fontsize=5.5)
ax.set_xticks(range(6)); ax.set_xticklabels(cs); ax.set_ylim(.86, .99); ax.set_ylabel("Mean accuracy (25 or 24 learners)")
ax.set_title("Breast Cancer: condition means (rank above bar)", fontsize=8); ax.legend(fontsize=5.8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(.5, -.1))
ax = axes[1]
labs = ["Audited", "Majority\nfallback", "Zero\nfallback"]; vals = [b.loc[m, "S4-S5_mean"] for m in ["audit", "majority", "zero"]]
dzs = [b.loc[m, "S4-S5_dz"] for m in ["audit", "majority", "zero"]]
ax.bar(range(3), vals, color=["#d0d0d0", "white", "#404040"], hatch="", edgecolor="black", lw=.5)
for i, (v, d) in enumerate(zip(vals, dzs)): ax.text(i, (v + .0015) if v >= 0 else .0015, f"d_z={d:+.2f}", ha="center", fontsize=6)
ax.axhline(0, color="black", lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=6.5)
ax.set_ylim(-.006, .042); ax.set_ylabel("Mean S4 − S5 accuracy"); ax.set_title("Sign of the S4 vs S5 contrast", fontsize=8)
fig.tight_layout(); save(fig, "fig4_masking")
print("ok")
