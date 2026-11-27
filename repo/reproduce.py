"""
reproduce.py
============

Single-file replication script for the preprocessing benchmark reported in the
accompanying manuscript. It runs the experiment, performs the statistical
analysis, and regenerates every figure and table.

Usage
-----
    python reproduce.py run        # run the benchmark (writes results_v2/*.json)
    python reproduce.py analyse    # statistical analysis, printed to stdout
    python reproduce.py figures    # Figures 1-4, as EPS and PNG, into figs/
    python reproduce.py tables     # every manuscript and supplementary table, into tables/
    python reproduce.py all        # the four steps above, in order

    python reproduce.py run Sylhet PIMA        # restrict to named datasets

Data
----
Three files are expected beside this script; the fourth dataset ships with
scikit-learn. Filenames are set in DATA below.

    diabetes_data_upload.csv                                  Sylhet
    Dataset_1___Pima_Indians_diabetes_dataset__PIDD_.xlsx     PIMA
    heart-disease-UCI.csv                                     Heart Disease
    (scikit-learn built-in)                                   Breast Cancer

In the Heart Disease file the label coded as 1 occurs in 165 of 303 records,
whereas the source database records disease presence in 139; the two encodings
are reversed relative to one another. Every quantity reported is invariant to a
global relabelling of a binary target, so no result is affected.

Design decisions that matter for interpretation
-----------------------------------------------
1. SCALING CONTROLS. S5 (StandardScaler) and S6 (RobustScaler) alter scale and
   location without altering distributional shape, and serve as the reference
   against which the shape-changing transformations are tested. Comparing a
   power transformation only against raw features confounds the two effects,
   because library implementations of those transformations standardise their
   output by default.

2. BOX-COX POSITIVITY. The transformation is applied after a shift estimated on
   the training fold, x -> x - min(x_train) + eps. Clipping non-positive values
   to a small constant, a common alternative, collapses every value below the
   threshold onto a single point and destroys the lower tail.

3. NO SILENT FALLBACKS. Transformation failures, fit failures and single-class
   predictions are three distinct events and are recorded separately rather
   than absorbed by a bare exception handler or a constant default prediction.
   A cell in which every fold failed is reported as NaN, never as a number.

4. REPEATED CROSS-VALIDATION. Five seeds by ten stratified folds gives fifty
   fits per (classifier, condition) pair, enabling confidence intervals.

5. FULL METRIC PANEL. Accuracy, balanced accuracy, weighted F1, weighted
   precision, weighted recall and ROC-AUC are stored per fold.

6. TWO MULTIPLICITY FAMILIES. The primary analysis corrects within each
   dataset, over the six conditions tested against S5. experiment_wide_holm()
   repeats the correction with the eight primary comparisons, S2 and S3 against
   S5 in each of the four datasets, treated as one family with m = 8. S4 is
   excluded because its output is not variance-standardized for tied features.
   No model is refitted; the same raw p values are re-adjusted.

Excluded from the panel: a Gaussian mixture model, whose cluster-to-class
assignment would have to be resolved against the evaluation labels.

Reproducibility
---------------
Results were produced with the versions listed in requirements.txt. Default
behaviours in these libraries change between releases, so a different
environment may shift the fourth decimal place. Seeds are fixed below and every
estimator that accepts random_state receives the seed of its cross-validation
repetition. n_jobs settings affect runtime only, not results.
"""

import itertools
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t as t_dist, wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (PolynomialFeatures, PowerTransformer,
                                   QuantileTransformer, RobustScaler, StandardScaler)

# --------------------------------------------------------------- configuration

SEEDS = [42, 43, 44, 45, 46]
N_SPLITS = 10
RESULTS_DIR = "results_v2"
FIG_DIR = "figs"
TABLE_DIR = "tables"

DATA = {
    "sylhet": "diabetes_data_upload.csv",
    "pima": "Dataset_1___Pima_Indians_diabetes_dataset__PIDD_.xlsx",
    "heart": "heart-disease-UCI.csv",
}

DATASETS = ["Sylhet", "PIMA", "BreastCancer", "HeartDisease"]
DS_LABEL = {"Sylhet": "Sylhet", "PIMA": "PIMA",
            "BreastCancer": "Breast Cancer", "HeartDisease": "Heart Disease"}

SC_ORDER = ["S0_None", "S1_Polynomial", "S2_BoxCox", "S3_YeoJohnson",
            "S4_Quantile", "S5_Standard", "S6_Robust"]
SC_SHORT = {"S0_None": "S0 raw", "S1_Polynomial": "S1 poly", "S2_BoxCox": "S2 BC",
            "S3_YeoJohnson": "S3 YJ", "S4_Quantile": "S4 QT",
            "S5_Standard": "S5 std", "S6_Robust": "S6 rob"}
SC_CODE = {k: v.split()[0] for k, v in SC_SHORT.items()}

# Assigned a priori on mechanical grounds, before any results were examined.
REGIME1 = ["Logistic Regression", "Ridge Classifier", "SGD Classifier", "Perceptron",
           "KNN", "SVC", "Linear SVC", "Nu-SVC", "MLP", "LDA", "QDA",
           "Gaussian NB", "Gaussian Process"]
REGIME2 = ["Decision Tree", "Extra Tree", "Random Forest", "Extra Trees",
           "Gradient Boosting", "AdaBoost", "Bagging", "Hist Gradient Boosting",
           "XGBoost", "LightGBM", "CatBoost"]
# Bernoulli NB belongs to neither: its binarisation threshold makes it sensitive
# to location rather than to scale.

PRIMARY = ["S2_BoxCox", "S3_YeoJohnson"]   # S4 is exploratory, not scale-controlled


def regime(clf):
    return "1" if clf in REGIME1 else ("2" if clf in REGIME2 else "-")


# ---------------------------------------------------------------------- data

def load_sylhet():
    df = pd.get_dummies(pd.read_csv(DATA["sylhet"]), drop_first=True)
    tcol = [c for c in df.columns if "class" in c.lower()][0]
    return df.drop(tcol, axis=1).values.astype(float), df[tcol].values.astype(int)


def load_pima():
    df = pd.read_excel(DATA["pima"])
    return df.iloc[:, :-1].values.astype(float), df.iloc[:, -1].values.astype(int)


def load_breast_cancer_data():
    from sklearn.datasets import load_breast_cancer
    d = load_breast_cancer()
    return d.data.astype(float), d.target.astype(int)


def load_heart():
    df = pd.read_csv(DATA["heart"]).dropna()
    return df.iloc[:, :-1].values.astype(float), (df.iloc[:, -1] > 0).astype(int).values


LOADERS = {"Sylhet": load_sylhet, "PIMA": load_pima,
           "BreastCancer": load_breast_cancer_data, "HeartDisease": load_heart}


# ------------------------------------------------------------ transformations

def t_polynomial(Xtr, Xte):
    poly = PolynomialFeatures(2, include_bias=False)
    return poly.fit_transform(Xtr), poly.transform(Xte)


def t_boxcox(Xtr, Xte):
    """Box-Cox with a train-fitted positivity shift (not clipping)."""
    mins = Xtr.min(axis=0)
    shift = np.where(mins <= 0, -mins + 1e-6, 0.0)
    pt = PowerTransformer(method="box-cox")
    return pt.fit_transform(Xtr + shift), pt.transform(Xte + shift)


def t_yeojohnson(Xtr, Xte):
    pt = PowerTransformer(method="yeo-johnson")
    return pt.fit_transform(Xtr), pt.transform(Xte)


def t_quantile(Xtr, Xte):
    qt = QuantileTransformer(output_distribution="normal",
                             n_quantiles=min(1000, Xtr.shape[0]), random_state=0)
    return qt.fit_transform(Xtr), qt.transform(Xte)


def t_standard(Xtr, Xte):
    sc = StandardScaler()
    return sc.fit_transform(Xtr), sc.transform(Xte)


def t_robust(Xtr, Xte):
    sc = RobustScaler()
    return sc.fit_transform(Xtr), sc.transform(Xte)


ALL_SCENARIOS = {"S0_None": None, "S1_Polynomial": t_polynomial, "S2_BoxCox": t_boxcox,
                 "S3_YeoJohnson": t_yeojohnson, "S4_Quantile": t_quantile,
                 "S5_Standard": t_standard, "S6_Robust": t_robust}


def scenarios_for(ds):
    s = dict(ALL_SCENARIOS)
    if ds == "BreastCancer":      # degree-2 expansion gives 495 features for 569 rows
        s.pop("S1_Polynomial")
    return s


# --------------------------------------------------------------- classifiers

def get_classifiers():
    from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                               QuadraticDiscriminantAnalysis)
    from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                                  ExtraTreesClassifier, GradientBoostingClassifier,
                                  HistGradientBoostingClassifier, RandomForestClassifier)
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.linear_model import (LogisticRegression, Perceptron,
                                      RidgeClassifier, SGDClassifier)
    from sklearn.naive_bayes import BernoulliNB, GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, LinearSVC, NuSVC
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier

    def factory(s):
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=s),
            "Ridge Classifier": RidgeClassifier(),
            "SGD Classifier": SGDClassifier(max_iter=1000, random_state=s),
            "Perceptron": Perceptron(max_iter=1000, random_state=s),
            "Gaussian NB": GaussianNB(),
            "Bernoulli NB": BernoulliNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=s),
            "Extra Tree": ExtraTreeClassifier(random_state=s),
            "KNN": KNeighborsClassifier(n_jobs=-1),
            "SVC": SVC(random_state=s),
            "Linear SVC": LinearSVC(max_iter=2000, random_state=s),
            "Nu-SVC": NuSVC(random_state=s),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=s, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=s),
            "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=s),
            "Bagging": BaggingClassifier(n_estimators=10, random_state=s, n_jobs=-1),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=s),
            "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=s),
            "LDA": LinearDiscriminantAnalysis(),
            "QDA": QuadraticDiscriminantAnalysis(),
            "Gaussian Process": GaussianProcessClassifier(random_state=s),
            "XGBoost": XGBClassifier(n_estimators=100, random_state=s,
                                     eval_metric="logloss", verbosity=0, n_jobs=-1),
            "LightGBM": LGBMClassifier(n_estimators=100, random_state=s, verbose=-1, n_jobs=-1),
            "CatBoost": CatBoostClassifier(n_estimators=100, random_state=s, verbose=0),
        }
    return factory


CLF_NAMES = list(get_classifiers()(0).keys())
CLF_ORDER = REGIME1 + REGIME2 + ["Bernoulli NB"]


# -------------------------------------------------------------- experiment

def score_probs(model, Xte):
    """Positive-class score for ROC-AUC, or None if the estimator exposes neither."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(Xte)[:, 1]
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        try:
            return np.asarray(model.decision_function(Xte)).ravel()
        except Exception:
            pass
    return None


def run_pair(clf_name, X, y, transform_fn):
    """Five seeds by ten folds for one (classifier, condition) pair.

    Failures are recorded, never absorbed: a fold whose transformation or fit
    failed contributes NaN and is excluded from the aggregates.
    """
    factory = get_classifiers()
    rows, transform_failures, fit_failures = [], [], []

    for seed in SEEDS:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for k, (tri, tei) in enumerate(cv.split(X, y)):
            Xtr, Xte = X[tri].copy(), X[tei].copy()
            ytr, yte = y[tri], y[tei]

            if transform_fn is not None:
                try:
                    Xtr, Xte = transform_fn(Xtr, Xte)
                except Exception as e:
                    transform_failures.append(f"seed{seed}/fold{k}: {type(e).__name__}: {e}")
                    rows.append({"seed": seed, "fold": k, "acc": np.nan, "bacc": np.nan,
                                 "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan,
                                 "status": "transform_failed"})
                    continue

            if not np.isfinite(Xtr).all() or not np.isfinite(Xte).all():
                transform_failures.append(f"seed{seed}/fold{k}: non-finite values after transform")
                rows.append({"seed": seed, "fold": k, "acc": np.nan, "bacc": np.nan,
                             "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan,
                             "status": "nonfinite"})
                continue

            try:
                model = factory(seed)[clf_name]
                model.fit(Xtr, ytr)
                pred = model.predict(Xte)
                sc = score_probs(model, Xte)
            except Exception as e:
                fit_failures.append(f"seed{seed}/fold{k}: {type(e).__name__}: {e}")
                rows.append({"seed": seed, "fold": k, "acc": np.nan, "bacc": np.nan,
                             "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan,
                             "status": "fit_failed"})
                continue

            try:
                auc = float(roc_auc_score(yte, sc)) if sc is not None else np.nan
            except Exception:
                auc = np.nan

            rows.append({
                "seed": seed, "fold": k,
                "acc": float(accuracy_score(yte, pred)),
                "bacc": float(balanced_accuracy_score(yte, pred)),
                "f1": float(f1_score(yte, pred, average="weighted", zero_division=0)),
                "prec": float(precision_score(yte, pred, average="weighted", zero_division=0)),
                "rec": float(recall_score(yte, pred, average="weighted", zero_division=0)),
                "auc": auc,
                "n_pred_classes": int(len(np.unique(pred))),
                "status": "ok",
            })

    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"]
    per_seed_sd = ok.groupby("seed")["acc"].std(ddof=1) if len(ok) else pd.Series(dtype=float)

    return {
        "n_ok": int(len(ok)), "n_total": int(len(df)),
        "acc_mean": float(ok["acc"].mean()) if len(ok) else np.nan,
        "acc_sd_across_all": float(ok["acc"].std(ddof=1)) if len(ok) else np.nan,
        "acc_fold_sd_mean": float(per_seed_sd.mean()) if len(per_seed_sd) else np.nan,
        "bacc_mean": float(ok["bacc"].mean()) if len(ok) else np.nan,
        "f1_mean": float(ok["f1"].mean()) if len(ok) else np.nan,
        "prec_mean": float(ok["prec"].mean()) if len(ok) else np.nan,
        "rec_mean": float(ok["rec"].mean()) if len(ok) else np.nan,
        "auc_mean": float(ok["auc"].mean()) if len(ok) and ok["auc"].notna().any() else np.nan,
        "collapsed_folds": int((ok["n_pred_classes"] == 1).sum()) if len(ok) else 0,
        "transform_failures": transform_failures[:5],
        "n_transform_failures": len(transform_failures),
        "fit_failures": fit_failures[:5],
        "n_fit_failures": len(fit_failures),
        "per_fold": rows,
    }


def run_dataset(ds):
    """Run every (classifier, condition) pair for one dataset, checkpointing as it goes."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{ds}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    X, y = LOADERS[ds]()
    scen = scenarios_for(ds)
    print(f"\n=== {ds}  X={X.shape}  pos_rate={y.mean():.4f}  conditions={list(scen)} ===",
          flush=True)

    for name in CLF_NAMES:
        res.setdefault(name, {})
        for sname, fn in scen.items():
            if sname in res[name]:
                continue
            t0 = time.time()
            try:
                res[name][sname] = run_pair(name, X, y, fn)
            except Exception:
                print(f"  !! {name}/{sname} crashed:\n{traceback.format_exc()}", flush=True)
                continue
            r = res[name][sname]
            flag = ""
            if r["n_fit_failures"]:
                flag += f" FITFAIL={r['n_fit_failures']}"
            if r["n_transform_failures"]:
                flag += f" TRFAIL={r['n_transform_failures']}"
            if r["collapsed_folds"]:
                flag += f" COLLAPSE={r['collapsed_folds']}"
            print(f"  {ds:13s} {name:24s} {sname:15s} "
                  f"acc={r['acc_mean']:.4f} auc={r['auc_mean']:.4f} "
                  f"({time.time()-t0:.1f}s){flag}", flush=True)
            json.dump(res, open(out, "w"))
    json.dump(res, open(out, "w"))
    return res


# ---------------------------------------------------------------- analysis

def load_results(ds):
    return json.load(open(os.path.join(RESULTS_DIR, f"{ds}.json")))


def usable(res, scen):
    """Classifiers with a finite mean in every condition under consideration."""
    return sorted(c for c, d in res.items()
                  if all(s in d and np.isfinite(d[s]["acc_mean"]) for s in scen))


def cohens_dz(treat, base):
    diff = np.asarray(treat) - np.asarray(base)
    sd = diff.std(ddof=1)
    return 0.0 if sd == 0 else float(diff.mean() / sd)


def interpret(d):
    a = abs(d)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def holm(pvals):
    """Holm step-down adjustment, monotone in the ordered raw values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj, run = [0.0] * m, 0.0
    for rank, idx in enumerate(order):
        run = max(run, pvals[idx] * (m - rank))
        adj[idx] = min(run, 1.0)
    return adj


def paired_tests(res, clfs, scen, reference):
    """Wilcoxon of every condition against `reference`, Holm-corrected as one family."""
    ref = [res[c][reference]["acc_mean"] for c in clfs]
    names, raw, ds = [], [], []
    for s in scen:
        if s == reference:
            continue
        v = [res[c][s]["acc_mean"] for c in clfs]
        if np.allclose(v, ref):
            p = 1.0
        else:
            try:
                p = float(wilcoxon(v, ref).pvalue)
            except Exception:
                p = 1.0
        names.append(s)
        raw.append(p)
        ds.append(cohens_dz(v, ref))
    return pd.DataFrame({"scenario": names, "raw_p": raw, "holm_p": holm(raw),
                         "d_z": ds, "effect": [interpret(x) for x in ds],
                         "sig": [a < 0.05 for a in holm(raw)]})


def ci95(res, clf, scen):
    """95% CI of the mean accuracy over the five seed-level means."""
    rows = pd.DataFrame(res[clf][scen]["per_fold"])
    ok = rows[rows["status"] == "ok"]
    if not len(ok):
        return (np.nan, np.nan)
    per_seed = ok.groupby("seed")["acc"].mean()
    m, sd, n = per_seed.mean(), per_seed.std(ddof=1), len(per_seed)
    h = t_dist.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return (float(m - h), float(m + h))


def analyse(ds):
    res = load_results(ds)
    scen = [s for s in SC_ORDER if any(s in d for d in res.values())]
    clfs = usable(res, scen)

    means = {s: float(np.mean([res[c][s]["acc_mean"] for c in clfs])) for s in scen}
    chi2, p = friedmanchisquare(*[[res[c][s]["acc_mean"] for c in clfs] for s in scen])

    r1 = [c for c in REGIME1 if c in clfs]
    chi2r, pr = friedmanchisquare(*[[res[c][s]["acc_mean"] for c in r1] for s in scen])

    return {"dataset": ds, "n_clf": len(clfs), "scenarios": scen,
            "excluded": sorted(set(res) - set(clfs)), "means": means,
            "friedman_all": (float(chi2), float(p), len(clfs)),
            "friedman_r1": (float(chi2r), float(pr), len(r1)),
            "vs_S0": paired_tests(res, clfs, scen, "S0_None"),
            "vs_S5": paired_tests(res, clfs, scen, "S5_Standard"),
            "res": res, "clfs": clfs, "r1": r1}


def experiment_wide_holm():
    """Sensitivity analysis for the choice of multiplicity family.

    The primary analysis corrects within each dataset, over the six conditions
    tested against S5. Here the eight primary comparisons -- Box-Cox and
    Yeo-Johnson against S5, in each of the four datasets -- are treated instead
    as a single experiment-wide family and re-adjusted with m = 8. Quantile
    mapping is excluded because its output is not variance-standardized for
    tied or discrete features, so it is not a scale-controlled comparison.

    No model is refitted: the same raw p values are simply re-adjusted. The two
    families differ in composition as well as in size, so the two adjusted
    values are not nested.
    """
    rows = []
    for ds in DATASETS:
        tab = analyse(ds)["vs_S5"].set_index("scenario")
        for cond in PRIMARY:
            r = tab.loc[cond]
            rows.append({"dataset": DS_LABEL[ds],
                         "comparison": cond.split("_")[0] + " vs S5",
                         "raw_p": float(r["raw_p"]),
                         "holm_p_dataset": float(r["holm_p"]),
                         "cohens_dz": float(r["d_z"])})
    for r, p in zip(rows, holm([r["raw_p"] for r in rows])):
        r["holm_p_experiment"] = float(p)
        r["sig_dataset"] = r["holm_p_dataset"] < 0.05
        r["sig_experiment"] = r["holm_p_experiment"] < 0.05
    return pd.DataFrame(rows)


def failure_report(ds):
    res = load_results(ds)
    rows = []
    for c, d in res.items():
        for s, v in d.items():
            if v["n_fit_failures"] or v["n_transform_failures"] or v.get("collapsed_folds", 0):
                rows.append({"dataset": ds, "classifier": c, "condition": SC_SHORT.get(s, s),
                             "fit_fail": v["n_fit_failures"],
                             "tr_fail": v["n_transform_failures"],
                             "collapsed": v.get("collapsed_folds", 0), "n_ok": v["n_ok"],
                             "acc": round(v["acc_mean"], 4) if np.isfinite(v["acc_mean"]) else None,
                             "example": (v["fit_failures"] + v["transform_failures"])[:1]})
    return pd.DataFrame(rows)


def print_analysis(datasets):
    summary = []
    for ds in datasets:
        if not os.path.exists(os.path.join(RESULTS_DIR, f"{ds}.json")):
            continue
        a = analyse(ds)
        print("=" * 78)
        print(f"{ds}   n_clf={a['n_clf']}   excluded={a['excluded']}")
        print("-" * 78)
        print("condition means:", {SC_SHORT[k]: round(v, 4) for k, v in a["means"].items()})
        print(f"Friedman all  : chi2={a['friedman_all'][0]:.3f} p={a['friedman_all'][1]:.4g} "
              f"N={a['friedman_all'][2]}")
        print(f"Friedman R1   : chi2={a['friedman_r1'][0]:.3f} p={a['friedman_r1'][1]:.4g} "
              f"N={a['friedman_r1'][2]}")
        print("\n-- vs S0 (raw features) --")
        print(a["vs_S0"].to_string(index=False))
        print("\n-- vs S5 (StandardScaler): the comparison that isolates shape --")
        print(a["vs_S5"].to_string(index=False))
        print()
        for s, m in a["means"].items():
            summary.append({"dataset": ds, "condition": SC_SHORT[s], "mean_acc": round(m, 4)})

    if summary:
        print("=" * 78)
        print(pd.DataFrame(summary).pivot(index="dataset", columns="condition",
                                          values="mean_acc").to_string())
    if all(os.path.exists(os.path.join(RESULTS_DIR, f"{d}.json")) for d in DATASETS):
        print("=" * 78)
        print("Experiment-wide Holm sensitivity analysis (Supplementary Table SM15)")
        print("-" * 78)
        ew = experiment_wide_holm()
        print(ew.to_string(index=False))
        n = len(ew)
        print(f"\nSignificant under dataset-specific correction: {int(ew.sig_dataset.sum())} of {n}")
        print(f"Significant under experiment-wide correction:  {int(ew.sig_experiment.sum())} of {n}")


# ----------------------------------------------------------------- figures

def make_figures():
    """Figures 1-4, written twice: EPS for the journal and PNG at 300 dpi.

    Widths follow the journal's column measures, 85 mm single and 178 mm
    double. Greyscale throughout, with hatching to separate series, so that no
    information depends on colour.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Nimbus Sans", "DejaVu Sans"],
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                         "ps.fonttype": 42, "pdf.fonttype": 42})
    os.makedirs(FIG_DIR, exist_ok=True)
    SINGLE, DOUBLE = 3.35, 7.01
    R = {d: load_results(d) for d in DATASETS}

    def ok(d, c, s):
        v = R[d].get(c, {}).get(s)
        return v is not None and v["acc_mean"] is not None and np.isfinite(v["acc_mean"])

    def save(fig, name):
        fig.savefig(f"{FIG_DIR}/{name}.eps", bbox_inches="tight")
        fig.savefig(f"{FIG_DIR}/{name}.png", bbox_inches="tight", dpi=300)
        plt.close(fig)

    # Figure 1 -------------------------------------------------- double column
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.3))
    for ax, d in zip(axes, DATASETS):
        present = [s for s in SC_ORDER if any(ok(d, c, s) for c in R[d])]
        clf = [c for c in R[d] if all(ok(d, c, s) for s in present)]
        vals = [np.mean([R[d][c][s]["acc_mean"] for c in clf]) for s in present]
        for i, (s, v) in enumerate(zip(present, vals)):
            shade = "0.80" if s in ("S0_None", "S1_Polynomial") else (
                "0.35" if s == "S5_Standard" else "0.60")
            ax.bar(i, v, color=shade, hatch="///" if s == "S5_Standard" else None,
                   edgecolor="black", linewidth=0.4)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([SC_CODE[s] for s in present], fontsize=7)
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.45 + 0.004
        ax.set_ylim(lo - pad, hi + pad * 0.6)
        ax.set_title(DS_LABEL[d], fontsize=8)
        ax.tick_params(axis="y", labelsize=6.5)
    axes[0].set_ylabel("Mean accuracy", fontsize=8)
    fig.tight_layout()
    save(fig, "figure1")

    # Figure 2 -------------------------------------------------- double column
    def gain(d, names):
        return float(np.mean([R[d][c]["S5_Standard"]["acc_mean"] - R[d][c]["S0_None"]["acc_mean"]
                              for c in names if ok(d, c, "S5_Standard") and ok(d, c, "S0_None")]))

    fig, ax = plt.subplots(figsize=(DOUBLE, 2.6))
    w, x = 0.36, np.arange(4)
    g1, g2 = [gain(d, REGIME1) for d in DATASETS], [gain(d, REGIME2) for d in DATASETS]
    ax.bar(x - w / 2, g1, w, label="Regime 1 (distance / kernel / gradient)",
           color="0.35", hatch="///", edgecolor="black", linewidth=0.4)
    ax.bar(x + w / 2, g2, w, label="Regime 2 (split-based trees and ensembles)",
           color="0.80", edgecolor="black", linewidth=0.4)
    for xi, v in zip(x - w / 2, g1):
        ax.text(xi, v + 0.002, f"{v:+.3f}", ha="center", fontsize=6.5)
    for xi, v in zip(x + w / 2, g2):
        ax.text(xi, v + 0.002, f"{v:+.3f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="k", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], fontsize=8)
    ax.set_ylabel("Accuracy gain from\nstandardisation (S5 - S0)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_ylim(-0.012, 0.105)
    fig.tight_layout()
    save(fig, "figure2")

    # Figure 3 -------------------------------------------- single column, tall
    M = np.full((len(CLF_ORDER), 4), np.nan)
    for j, d in enumerate(DATASETS):
        for i, c in enumerate(CLF_ORDER):
            if ok(d, c, "S5_Standard") and ok(d, c, "S0_None"):
                M[i, j] = R[d][c]["S5_Standard"]["acc_mean"] - R[d][c]["S0_None"]["acc_mean"]

    fig, ax = plt.subplots(figsize=(SINGLE, 6.2))
    vmax = np.nanmax(M)
    im = ax.imshow(M, cmap="Greys", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(CLF_ORDER)))
    ax.set_yticklabels(CLF_ORDER, fontsize=6)
    for i in range(len(CLF_ORDER)):
        for j in range(4):
            finite = np.isfinite(M[i, j])
            ax.text(j, i, "n/a" if not finite else f"{M[i, j]:+.02f}",
                    ha="center", va="center", fontsize=5,
                    color="grey" if not finite else ("white" if M[i, j] > vmax * 0.55 else "black"))
    ax.axhline(len(REGIME1) - 0.5, color="k", linewidth=1.3)
    ax.axhline(len(REGIME1) + len(REGIME2) - 0.5, color="k", linewidth=0.9, linestyle=":")
    fig.colorbar(im, ax=ax, shrink=0.5, label="Accuracy gain (S5 - S0)")
    fig.tight_layout()
    save(fig, "figure3")

    # Figure 4 -------------------------------------------------- double column
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.6))
    x, w = np.arange(4), 0.2
    series = [("Accuracy, raw", "0.85", None), ("AUC, raw", "0.85", "///"),
              ("Accuracy, z-scored", "0.45", None), ("AUC, z-scored", "0.45", "///")]
    data = [[R[d]["SVC"]["S0_None"]["acc_mean"] for d in DATASETS],
            [R[d]["SVC"]["S0_None"]["auc_mean"] for d in DATASETS],
            [R[d]["SVC"]["S5_Standard"]["acc_mean"] for d in DATASETS],
            [R[d]["SVC"]["S5_Standard"]["auc_mean"] for d in DATASETS]]
    for k, ((lab, col, h), vals) in enumerate(zip(series, data)):
        ax.bar(x + (k - 1.5) * w, vals, w, label=lab, color=col, hatch=h,
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], fontsize=8)
    ax.set_ylim(0.4, 1.06)
    ax.set_ylabel("Score", fontsize=8)
    ax.legend(fontsize=6.5, ncol=4, frameon=False, loc="upper center")
    fig.tight_layout()
    save(fig, "figure4")

    print("Figures written to", FIG_DIR, "(EPS and PNG)")


# ------------------------------------------------------------------ tables

def make_tables():
    """Every manuscript and supplementary table, as CSV."""
    os.makedirs(TABLE_DIR, exist_ok=True)

    # Table 3: condition means and Friedman statistics
    rows = []
    for ds in DATASETS:
        a = analyse(ds)
        r = {"dataset": ds, "n_classifiers": a["n_clf"], "excluded": ";".join(a["excluded"])}
        for s in SC_ORDER:
            r[SC_SHORT[s]] = round(a["means"][s], 4) if s in a["means"] else None
        r["friedman_chi2"] = round(a["friedman_all"][0], 3)
        r["friedman_p"] = a["friedman_all"][1]
        r["friedman_chi2_regime1"] = round(a["friedman_r1"][0], 3)
        r["friedman_p_regime1"] = a["friedman_r1"][1]
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{TABLE_DIR}/table3_condition_means.csv", index=False)

    # Tables 4 and 5: pairwise tests against S5 and against S0
    rows = []
    for ds in DATASETS:
        a = analyse(ds)
        for ref, tab in [("S5_Standard", a["vs_S5"]), ("S0_None", a["vs_S0"])]:
            for _, t in tab.iterrows():
                rows.append({"dataset": ds, "reference": SC_SHORT[ref],
                             "condition": SC_SHORT[t["scenario"]],
                             "mean_difference": round(a["means"][t["scenario"]] - a["means"][ref], 4),
                             "raw_p": round(t["raw_p"], 5), "holm_p": round(t["holm_p"], 5),
                             "cohens_dz": round(t["d_z"], 3), "effect": t["effect"],
                             "significant": bool(t["sig"])})
    df = pd.DataFrame(rows)
    df[df.reference == "S5 std"].to_csv(f"{TABLE_DIR}/table4_vs_standardisation.csv", index=False)
    df[df.reference == "S0 raw"].to_csv(f"{TABLE_DIR}/table5_vs_raw.csv", index=False)

    # Table 6: regime decomposition
    rows = []
    for ds in DATASETS:
        res = load_results(ds)

        def gain(names):
            v = []
            for c in names:
                a5 = res.get(c, {}).get("S5_Standard", {}).get("acc_mean")
                a0 = res.get(c, {}).get("S0_None", {}).get("acc_mean")
                if a5 is not None and a0 is not None and np.isfinite(a5) and np.isfinite(a0):
                    v.append(a5 - a0)
            return float(np.mean(v)), len(v)

        g1, n1 = gain(REGIME1)
        g2, n2 = gain(REGIME2)
        rows.append({"dataset": ds, "n_regime1": n1, "regime1_gain": round(g1, 4),
                     "n_regime2": n2, "regime2_gain": round(g2, 4)})
    pd.DataFrame(rows).to_csv(f"{TABLE_DIR}/table6_regime_gains.csv", index=False)

    # Table SM15: experiment-wide Holm sensitivity analysis
    experiment_wide_holm().round(4).to_csv(
        f"{TABLE_DIR}/supplementary_experiment_wide_holm.csv", index=False)

    # Supplementary: full per-classifier results
    rows = []
    for ds in DATASETS:
        res = load_results(ds)
        for c, d in res.items():
            for s, v in d.items():
                lo, hi = ci95(res, c, s) if v["n_ok"] else (np.nan, np.nan)

                def rnd(x, n=4):
                    return round(x, n) if x is not None and np.isfinite(x) else None

                rows.append({"dataset": ds, "classifier": c, "regime": regime(c),
                             "condition": SC_SHORT.get(s, s),
                             "acc_mean": rnd(v["acc_mean"]), "ci95_lo": rnd(lo), "ci95_hi": rnd(hi),
                             "fold_sd": rnd(v["acc_fold_sd_mean"]),
                             "balanced_acc": rnd(v["bacc_mean"]), "f1_weighted": rnd(v["f1_mean"]),
                             "precision_weighted": rnd(v["prec_mean"]),
                             "recall_weighted": rnd(v["rec_mean"]), "auc": rnd(v["auc_mean"]),
                             "n_folds_ok": v["n_ok"], "n_fit_failures": v["n_fit_failures"],
                             "n_transform_failures": v["n_transform_failures"],
                             "n_single_class_folds": v.get("collapsed_folds", 0)})
    pd.DataFrame(rows).to_csv(f"{TABLE_DIR}/supplementary_full_results.csv", index=False)

    # Supplementary: failure log
    pd.concat([failure_report(d) for d in DATASETS]).to_csv(
        f"{TABLE_DIR}/supplementary_failure_log.csv", index=False)

    # Supplementary: relative change in within-fold dispersion
    rows = []
    for ds in DATASETS:
        res = load_results(ds)
        for c, d in res.items():
            sd = {s: (d[s]["acc_fold_sd_mean"] if s in d else None) for s in SC_ORDER}

            def rel(cond, ref):
                x, y = sd.get(cond), sd.get(ref)
                if x is None or y is None or not np.isfinite(x) or not np.isfinite(y) or y == 0:
                    return None
                return round(100 * (x - y) / y, 2)   # negative = reduced dispersion

            rows.append({"dataset": ds, "classifier": c, "regime": regime(c),
                         **{f"sd_{SC_CODE[s]}": (round(sd[s], 4) if sd.get(s) is not None
                                                 and np.isfinite(sd[s]) else None)
                            for s in SC_ORDER},
                         "pct_S5_vs_S0": rel("S5_Standard", "S0_None"),
                         "pct_S3_vs_S5": rel("S3_YeoJohnson", "S5_Standard"),
                         "pct_S2_vs_S5": rel("S2_BoxCox", "S5_Standard"),
                         "pct_S4_vs_S5": rel("S4_Quantile", "S5_Standard")})
    pd.DataFrame(rows).to_csv(f"{TABLE_DIR}/supplementary_sd_change.csv", index=False)

    print("Tables written to", TABLE_DIR)


# -------------------------------------------------------------------- main

USAGE = __doc__.split("Usage\n-----\n")[1].split("\nData\n")[0]


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    cmd, rest = argv[0], argv[1:]
    targets = [d for d in rest if d in LOADERS] or DATASETS

    if cmd == "run":
        for ds in targets:
            run_dataset(ds)
        print("\nDONE", flush=True)
    elif cmd == "analyse":
        print_analysis(targets)
    elif cmd == "figures":
        make_figures()
    elif cmd == "tables":
        make_tables()
    elif cmd == "all":
        for ds in targets:
            run_dataset(ds)
        print_analysis(targets)
        make_figures()
        make_tables()
    else:
        print(f"unknown command: {cmd}\n")
        print(USAGE)


if __name__ == "__main__":
    main(sys.argv[1:])
