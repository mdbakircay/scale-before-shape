"""Revised analysis of the per-fold benchmark results (original 7 conditions + new S4Z)."""
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
SP = __import__('os').environ.get('SBS_ROOT', '.')
OUT = SP + '/work/out'; os.makedirs(OUT, exist_ok=True)
DS = ["Sylhet", "PIMA", "BreastCancer", "HeartDisease"]
LAB = {"Sylhet": "Sylhet", "PIMA": "PIMA", "BreastCancer": "Breast Cancer", "HeartDisease": "Heart Disease"}
C = {"S0": "S0_None", "S1": "S1_Polynomial", "S2": "S2_BoxCox", "S3": "S3_YeoJohnson",
     "S4": "S4_Quantile", "S5": "S5_Standard", "S6": "S6_Robust", "S4Z": "S4Z"}
TREES = ["Decision Tree", "Extra Tree", "Random Forest", "Extra Trees", "Gradient Boosting", "AdaBoost",
         "Bagging", "Hist Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"]
AFFINE = ["LDA", "QDA", "Gaussian NB"]
FULL = ["Logistic Regression", "Ridge Classifier", "SGD Classifier", "Perceptron", "KNN", "SVC",
        "Linear SVC", "Nu-SVC", "MLP", "Gaussian Process"]
SHAPE = FULL + AFFINE          # identical in membership to the original Regime 1
ALL = FULL + AFFINE + TREES + ["Bernoulli NB"]
DELTA = 0.01                   # equivalence margin (accuracy units)
RNG = np.random.default_rng(2026)

R = {}
for ds in DS:
    r = json.load(open(f'{SP}/repo/results_v2/{ds}.json'))
    z = json.load(open(f'{SP}/work/s4z_{ds}.json'))
    for c in r: r[c]["S4Z"] = z[c]
    R[ds] = r

def acc(ds, c, s):
    v = R[ds][c].get(C[s]); return np.nan if v is None else v["acc_mean"]

def conds(ds):
    return [s for s in ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S4Z"] if C[s] in R[ds]["SVC"]]

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1)
    return adj

def wil(d):
    d = np.asarray(d)
    if np.allclose(d, 0): return 1.0
    return float(stats.wilcoxon(d).pvalue)

def dz(d):
    d = np.asarray(d); s = d.std(ddof=1); return 0.0 if s == 0 else float(d.mean() / s)

def tost(d, delta=DELTA):
    d = np.asarray(d); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0: return 0.0 if abs(m) < delta else 1.0
    p1 = stats.t.sf((m + delta) / se, n - 1); p2 = stats.t.cdf((m - delta) / se, n - 1)
    return float(max(p1, p2))

def ci(d):
    d = np.asarray(d); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean() - h), float(d.mean() + h)

def bsr(d, rope=DELTA, s=0.5, nsamp=20000):
    """Bayesian signed-rank test (Benavoli et al. 2017) with a pseudo-observation at 0."""
    z = np.concatenate([[0.0], np.asarray(d, float)]); n = len(z)
    S = z[:, None] + z[None, :]
    L = (S < -2 * rope).astype(float); Rr = (S > 2 * rope).astype(float); O = 1 - L - Rr
    w = RNG.dirichlet(np.r_[s, np.ones(n - 1)], nsamp)
    pl = np.einsum('ki,ij,kj->k', w, L, w); pr = np.einsum('ki,ij,kj->k', w, Rr, w); po = np.einsum('ki,ij,kj->k', w, O, w)
    win = np.argmax(np.c_[pl, po, pr], 1)
    return [float((win == k).mean()) for k in range(3)]  # P(left), P(rope), P(right)

res = {"meta": {"delta": DELTA}}

# ---------------------------------------------------------------- condition means & Friedman (all usable classifiers)
fr = []
for ds in DS:
    cs = [s for s in conds(ds) if s != "S4Z"]
    blocks = [c for c in ALL if all(np.isfinite(acc(ds, c, s)) for s in cs)]
    M = np.array([[acc(ds, c, s) for s in cs] for c in blocks])
    ch, p = stats.friedmanchisquare(*M.T)
    blocks_ss = [c for c in SHAPE if c in blocks]
    Ms = np.array([[acc(ds, c, s) for s in cs] for c in blocks_ss]); chs, ps = stats.friedmanchisquare(*Ms.T)
    row = {"dataset": LAB[ds], "N": len(blocks), "df": len(cs) - 1, "chi2": ch, "p": p, "N_ss": len(blocks_ss), "chi2_ss": chs, "p_ss": ps}
    for j, s in enumerate(cs): row[s] = M[:, j].mean()
    # S4Z mean over same blocks
    row["S4Z"] = np.mean([acc(ds, c, "S4Z") for c in blocks])
    fr.append(row)
res["friedman"] = fr
pd.DataFrame(fr).to_csv(f"{OUT}/friedman_means.csv", index=False)

# ---------------------------------------------------------------- pre-specified (original) analysis, all blocks, Holm m=6 per dataset
pre = []
for ds in DS:
    cs = [s for s in conds(ds) if s != "S4Z"]
    blocks = [c for c in ALL if all(np.isfinite(acc(ds, c, s)) for s in cs)]
    rows = []
    for s in cs:
        if s == "S5": continue
        d = np.array([acc(ds, c, s) - acc(ds, c, "S5") for c in blocks])
        rows.append({"dataset": LAB[ds], "contrast": f"{s}-S5", "N": len(blocks), "mean": d.mean(), "raw_p": wil(d), "dz": dz(d)})
    for r_, h in zip(rows, holm([r_["raw_p"] for r_ in rows])): r_["holm_p_m"] = len(rows); r_["holm_p"] = h
    pre += rows
prim = [r_ for r_ in pre if r_["contrast"] in ("S2-S5", "S3-S5")]
for r_, h in zip(prim, holm([r_["raw_p"] for r_ in prim])): r_["holm_exp8"] = h
res["prespecified"] = pre
pd.DataFrame(pre).to_csv(f"{OUT}/prespecified.csv", index=False)

# ---------------------------------------------------------------- revised primary analysis: shape-sensitive learners, S2/S3/S4Z vs S5
rev = []
for ds in DS:
    for s in ["S2", "S3", "S4Z"]:
        blocks = [c for c in SHAPE if np.isfinite(acc(ds, c, s)) and np.isfinite(acc(ds, c, "S5"))]
        d = np.array([acc(ds, c, s) - acc(ds, c, "S5") for c in blocks])
        lo, hi = ci(d); pl, po, pr = bsr(d)
        rev.append({"dataset": LAB[ds], "contrast": f"{s}-S5", "N": len(blocks), "mean": d.mean(), "ci_lo": lo, "ci_hi": hi,
                    "raw_p": wil(d), "dz": dz(d), "tost_p": tost(d), "tost_p_005": tost(d, .005), "tost_p_02": tost(d, .02),
                    "P_left": pl, "P_rope": po, "P_right": pr, "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum())})
for r_, h in zip(rev, holm([r_["raw_p"] for r_ in rev])): r_["holm_p"] = h
for r_, h in zip(rev, holm([r_["tost_p"] for r_ in rev])): r_["tost_holm"] = h
res["revised"] = rev
pd.DataFrame(rev).to_csv(f"{OUT}/revised_primary.csv", index=False)

# exploratory S4 (unstandardised) vs S5 within shape-sensitive, and S4Z vs S4
ex = []
for ds in DS:
    for a, b in [("S4", "S5"), ("S4Z", "S4"), ("S6", "S5")]:
        blocks = [c for c in SHAPE if np.isfinite(acc(ds, c, a)) and np.isfinite(acc(ds, c, b))]
        d = np.array([acc(ds, c, a) - acc(ds, c, b) for c in blocks])
        ex.append({"dataset": LAB[ds], "contrast": f"{a}-{b}", "N": len(blocks), "mean": d.mean(), "raw_p": wil(d), "dz": dz(d)})
res["exploratory"] = ex
pd.DataFrame(ex).to_csv(f"{OUT}/exploratory.csv", index=False)

# ---------------------------------------------------------------- negative control: trees
neg = []
for ds in DS:
    for s in ["S2", "S3", "S4", "S4Z"]:
        d = np.array([acc(ds, c, s) - acc(ds, c, "S5") for c in TREES])
        neg.append({"dataset": LAB[ds], "contrast": f"{s}-S5", "mean": d.mean(), "max_abs": np.abs(d).max(), "n_exact0": int((np.abs(d) < 1e-12).sum()),
                    "worst": TREES[int(np.argmax(np.abs(d)))]})
res["negative_control"] = neg
pd.DataFrame(neg).to_csv(f"{OUT}/negative_control.csv", index=False)

# ---------------------------------------------------------------- scale effect S5 - S0 by invariance class
sc = []
for ds in DS:
    for name, grp in [("F", FULL), ("A", AFFINE), ("M", TREES), ("B", ["Bernoulli NB"])]:
        blocks = [c for c in grp if np.isfinite(acc(ds, c, "S0")) and np.isfinite(acc(ds, c, "S5"))]
        d = np.array([acc(ds, c, "S5") - acc(ds, c, "S0") for c in blocks])
        sc.append({"dataset": LAB[ds], "class": name, "N": len(blocks), "mean": d.mean() if len(d) else np.nan,
                   "max_abs": np.abs(d).max() if len(d) else np.nan, "p": wil(d) if len(d) > 5 else np.nan,
                   "min": d.min() if len(d) else np.nan, "max": d.max() if len(d) else np.nan})
res["scale_by_class"] = sc
pd.DataFrame(sc).to_csv(f"{OUT}/scale_by_class.csv", index=False)

# per-classifier S5-S0 (for figure)
pc = {LAB[ds]: {c: acc(ds, c, "S5") - acc(ds, c, "S0") for c in ALL} for ds in DS}
json.dump(pc, open(f"{OUT}/per_clf_gain.json", "w"))

# ---------------------------------------------------------------- power
def power(d, n, a=.05):
    df = n - 1; tc = stats.t.ppf(1 - a / 2, df); nc = d * np.sqrt(n)
    return stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
def mde(n):
    g = np.arange(.05, 3, .001); return float(g[np.argmax([power(x, n) >= .8 for x in g])])
pw = {"mde_24": mde(24), "mde_13": mde(13), "mde_12": mde(12), "power_037_24": float(power(.37, 24)),
      "n_for_037": int([n for n in range(5, 300) if power(.37, n) >= .8][0])}
pw["mde_13_wilcoxon"] = pw["mde_13"] / np.sqrt(3 / np.pi)   # ARE adjustment (normal parent)
res["power"] = pw

# ---------------------------------------------------------------- fold-level corrected resampled t-test (Nadeau & Bengio) per classifier, S3 vs S5 and S4Z vs S5
nb = []
for ds in DS:
    n = {"Sylhet": 520, "PIMA": 768, "BreastCancer": 569, "HeartDisease": 303}[ds]
    for s in ["S2", "S3", "S4Z"]:
        for c in SHAPE:
            a = R[ds][c].get(C[s]); b = R[ds][c].get(C["S5"])
            if a is None or not np.isfinite(a["acc_mean"]) or not np.isfinite(b["acc_mean"]): continue
            fa = {(f["seed"], f["fold"]): f["acc"] for f in a["per_fold"] if f["status"] == "ok"}
            fb = {(f["seed"], f["fold"]): f["acc"] for f in b["per_fold"] if f["status"] == "ok"}
            k = sorted(set(fa) & set(fb)); d = np.array([fa[x] - fb[x] for x in k])
            J = len(d); var = d.var(ddof=1)
            if var == 0: p = 1.0; t = 0.0
            else:
                t = d.mean() / np.sqrt((1 / J + 0.1 / 0.9) * var); p = 2 * stats.t.sf(abs(t), J - 1)
            nb.append({"dataset": LAB[ds], "contrast": f"{s}-S5", "classifier": c, "mean": d.mean(), "t": t, "p": p})
nbd = pd.DataFrame(nb); nbd["holm_within"] = np.nan
for (dsl, con), g in nbd.groupby(["dataset", "contrast"]):
    nbd.loc[g.index, "holm_within"] = holm(g["p"].values)
nbd.to_csv(f"{OUT}/nadeau_bengio.csv", index=False)
res["nb_summary"] = nbd.groupby(["dataset", "contrast"]).apply(lambda g: {"n": len(g), "raw_sig": int((g.p < .05).sum()), "holm_sig": int((g.holm_within < .05).sum()),
                     "sig_pos": [x for x in g[g.p < .05].classifier if g.set_index("classifier").loc[x, "mean"] > 0],
                     "sig_neg": [x for x in g[g.p < .05].classifier if g.set_index("classifier").loc[x, "mean"] < 0]}).to_dict()
res["nb_summary"] = {f"{k[0]}|{k[1]}": v for k, v in res["nb_summary"].items()}

# ---------------------------------------------------------------- masking scenarios
# majority-class rate of each dataset (per-fold majority share ~ global rate under stratification)
maj = {"Sylhet": 320 / 520, "PIMA": 500 / 768, "BreastCancer": 357 / 569, "HeartDisease": 165 / 303}
def acc_mask(ds, c, s, mode):
    v = acc(ds, c, s)
    if np.isfinite(v): return v
    if C[s] not in R[ds][c]: return np.nan
    return {"majority": maj[ds], "zero": 0.0, "audit": np.nan}[mode]
mk = []
for ds in DS:
    cs = [s for s in conds(ds) if s != "S4Z"]
    for mode in ["audit", "majority", "zero"]:
        blocks = [c for c in ALL if all(np.isfinite(acc_mask(ds, c, s, mode)) for s in cs)]
        M = np.array([[acc_mask(ds, c, s, mode) for s in cs] for c in blocks])
        ch, p = stats.friedmanchisquare(*M.T)
        means = dict(zip(cs, M.mean(0)))
        ranks = pd.Series(means).rank(ascending=False).to_dict()
        row = {"dataset": LAB[ds], "mode": mode, "N": len(blocks), "chi2": ch, "p": p}
        for s in cs:
            row["mean_" + s] = means[s]; row["rank_" + s] = ranks[s]
        for s in ["S0", "S2", "S3", "S4"]:
            d = np.array([acc_mask(ds, c, s, mode) - acc_mask(ds, c, "S5", mode) for c in blocks])
            row[f"{s}-S5_mean"] = d.mean(); row[f"{s}-S5_p"] = wil(d); row[f"{s}-S5_dz"] = dz(d)
        mk.append(row)
    # pairwise deletion (pandas default skipna): condition means over different block sets
    row = {"dataset": LAB[ds], "mode": "pairwise", "N": None}
    for s in cs:
        v = [acc(ds, c, s) for c in ALL]; row["mean_" + s] = np.nanmean(v); row["n_" + s] = int(np.isfinite(v).sum())
    means = {s: row["mean_" + s] for s in cs}; rk = pd.Series(means).rank(ascending=False).to_dict()
    for s in cs: row["rank_" + s] = rk[s]
    mk.append(row)
res["masking"] = mk
pd.DataFrame(mk).to_csv(f"{OUT}/masking.csv", index=False)

# ---------------------------------------------------------------- degeneracy & failure counts
fail = []
for ds in DS:
    for c in ALL:
        for s in conds(ds):
            v = R[ds][c][C[s]]
            if v["n_fit_failures"] or v["n_transform_failures"] or v["collapsed_folds"]:
                fail.append({"dataset": LAB[ds], "classifier": c, "cond": s, "fit_fail": v["n_fit_failures"], "tr_fail": v["n_transform_failures"],
                             "collapsed": v["collapsed_folds"], "acc": v["acc_mean"], "auc": v["auc_mean"], "bacc": v["bacc_mean"]})
res["failures"] = fail
pd.DataFrame(fail).to_csv(f"{OUT}/failures.csv", index=False)

# S4Z full means per classifier (supplement)
s4z = {LAB[ds]: {c: {"acc": R[ds][c]["S4Z"]["acc_mean"], "bacc": R[ds][c]["S4Z"]["bacc_mean"], "f1": R[ds][c]["S4Z"]["f1_mean"],
                     "auc": R[ds][c]["S4Z"]["auc_mean"], "sd": R[ds][c]["S4Z"]["acc_fold_sd_mean"]} for c in ALL} for ds in DS}
json.dump(s4z, open(f"{OUT}/s4z_cells.json", "w"), indent=1)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print("done")
