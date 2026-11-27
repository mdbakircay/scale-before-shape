import json, numpy as np, pandas as pd
SP = __import__('os').environ.get('SBS_ROOT', '.')
O = SP + '/work/out'
exec(open(SP + '/work/analysis.py').read().split('res = {"meta"')[0])
L = []
def P(x=""): L.append(x)
def f4(x): return "n/a" if x is None or not np.isfinite(x) else f"{x:.4f}"
def fp(x): return "<0.001" if x < .001 else f"{x:.3f}"
def table(cap, head, rows):
    P(f"Table: {cap}"); P(); P("| " + " | ".join(head) + " |"); P("|" + "---|" * len(head))
    for r in rows: P("| " + " | ".join(str(c) for c in r) + " |")
    P()

P("---"); P('title: "Supplementary Material"'); P('subtitle: "Failure Masking and Scale Attribution in Tabular Preprocessing Benchmarks: An Audit Framework and a Controlled Case Study"'); P("---"); P()
P("# Data and code availability"); P()
P("All per-fold results (38,750 scheduled fits), the failure log, the analysis scripts and the tooling probes are archived at https://doi.org/10.5281/zenodo.22883006 (version 1.1.0) and mirrored at https://github.com/mdbakircay/scale-before-shape. "
  "Library versions: scikit-learn 1.8.0, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1 (Python 3.11 or later). "
  "The S4+Z condition was run with the original experiment code and seeds. Before it was run, the data files were checked by regenerating the S5 per-fold accuracies of logistic regression, k-nearest neighbours and random forest on all four datasets: eleven of the twelve learner–dataset pairs reproduced all 50 fold accuracies exactly; for k-nearest neighbours on Sylhet one fold differed by one test record, attributable to tie-breaking among equidistant neighbours on binary features.")
P()

# S1 panel
panel = [("Logistic Regression","LogisticRegression","F","C=1.0, solver=lbfgs, max_iter=1000"),("Ridge Classifier","RidgeClassifier","F","alpha=1.0"),
("SGD Classifier","SGDClassifier","F","loss=hinge, penalty=l2, alpha=1e-4, max_iter=1000"),("Perceptron","Perceptron","F","max_iter=1000"),
("KNN","KNeighborsClassifier","F","n_neighbors=5, uniform weights, Minkowski p=2"),("SVC","SVC","F","C=1.0, kernel=rbf, gamma=scale"),
("Linear SVC","LinearSVC","F","C=1.0, squared hinge, max_iter=2000"),("Nu-SVC","NuSVC","F","nu=0.5, kernel=rbf, gamma=scale"),
("MLP","MLPClassifier","F","one hidden layer of 100 ReLU units, adam, max_iter=1000"),("Gaussian Process","GaussianProcessClassifier","F","1.0*RBF(1.0), n_restarts_optimizer=0"),
("LDA","LinearDiscriminantAnalysis","A","solver=svd"),("QDA","QuadraticDiscriminantAnalysis","A","reg_param=0.0"),("Gaussian NB","GaussianNB","A","var_smoothing=1e-9"),
("Decision Tree","DecisionTreeClassifier","M","gini, max_depth=None"),("Extra Tree","ExtraTreeClassifier","M","gini, max_depth=None"),
("Random Forest","RandomForestClassifier","M","100 trees"),("Extra Trees","ExtraTreesClassifier","M","100 trees"),
("Gradient Boosting","GradientBoostingClassifier","M","100 stages, learning_rate=0.1, max_depth=3"),("AdaBoost","AdaBoostClassifier","M","50 stages, learning_rate=1.0"),
("Bagging","BaggingClassifier","M","10 decision trees"),("Hist Gradient Boosting","HistGradientBoostingClassifier","M","max_iter=100, learning_rate=0.1"),
("XGBoost","XGBClassifier","M","100 trees, max_depth=6, learning_rate=0.3, eval_metric=logloss"),("LightGBM","LGBMClassifier","M","100 trees, num_leaves=31, learning_rate=0.1"),
("CatBoost","CatBoostClassifier","M","100 iterations"),("Bernoulli NB","BernoulliNB","none","alpha=1.0, binarize=0.0")]
table("Table S1. Classifier panel, invariance class and settings. All other settings are library defaults; every estimator that accepts a seed receives the seed of its cross-validation repetition. Class M: monotone-invariant; A: affine-invariant, shape-sensitive; F: sensitive to scale and shape. Classes A and F form the shape-sensitive set.",
      ["Learner", "Implementation", "Class", "Settings"], panel)

# S2 failure log
fl = pd.read_csv(f"{O}/failures.csv")
maj = {"Sylhet": 320/569 if False else 320/520, "PIMA": 500/768, "Breast Cancer": 357/569, "Heart Disease": 165/303}
rows = []
for _, r in fl.iterrows():
    ev = f"E1 fit failure ({int(r.fit_fail)}/50)" if r.fit_fail else f"E3 single-class ({int(r.collapsed)}/50)"
    rows.append([r.dataset, r.classifier, r.cond, ev, f4(r.acc), f4(r.bacc), f4(r.auc)])
table("Table S2. Complete log of execution-level events. No transformation failure (E1) or non-finite output (E2) occurred, and the 5,000 S4+Z fits produced no events. Fit failures were QDA LinAlgError exceptions (class covariance not of full rank). Cells with fit failures in all folds are reported as n/a and excluded from all inferential analyses; single-class predictions are retained.",
      ["Dataset", "Learner", "Cond.", "Event (folds)", "Accuracy", "Bal. acc.", "AUC"], rows)

# S3 S4 diagnostics (values from s4diag run)
table("Table S3. Training-fold diagnostics of quantile mapping (S4), averaged over the 50 training folds. The clipping bound of scikit-learn's QuantileTransformer is Φ⁻¹(1 − 10⁻⁷) = 5.199.",
      ["Dataset", "Largest |feature mean|", "Mean feature SD", "Largest feature SD", "Share of values at ±5.199"],
      [["Sylhet", "3.440", "4.702", "5.199", "0.938"], ["PIMA", "2.129", "1.768", "3.027", "0.136"],
       ["Breast Cancer", "0.060", "1.079", "1.235", "0.008"], ["Heart Disease", "3.655", "2.793", "4.884", "0.456"]])

# S4-S7 per-classifier accuracy
for k, ds in enumerate(DS):
    cs = conds(ds)
    order = [s for s in ["S0", "S1", "S2", "S3", "S4", "S4Z", "S5", "S6"] if s in cs]
    cls = {c: "F" for c in FULL}; cls.update({c: "A" for c in AFFINE}); cls.update({c: "M" for c in TREES}); cls["Bernoulli NB"] = "–"
    rows = [[c, cls[c]] + [f4(acc(ds, c, s)) for s in order] for c in ALL]
    table(f"Table S{4+k}. {LAB[ds]}: mean accuracy over five-times-repeated ten-fold cross-validation. n/a: every fold failed (Table S2).",
          ["Learner", "Class"] + [s.replace("S4Z", "S4+Z") for s in order], rows)

# S8 first analysis
pre = pd.read_csv(f"{O}/prespecified.csv")
rows = []
for _, r in pre.iterrows():
    rows.append([r.dataset, r.contrast.replace("-", " − "), int(r.N), f"{r['mean']:+.4f}", f"{r.raw_p:.4f}", f"{r.holm_p:.4f}",
                 f"{r.holm_exp8:.4f}" if np.isfinite(r.holm_exp8) else "—", f"{r.dz:+.3f}"])
table("Table S8. First (pooled) analysis, reproduced with consistent definitions. Blocks are all learners with a valid result in every condition (QDA excluded on Sylhet, Breast Cancer and Heart Disease). Wilcoxon signed-rank tests against S5; Holm adjustment within each dataset over all contrasts against S5 (m = 6, or m = 5 for Breast Cancer, where S1 is absent); experiment-wide Holm over the eight S2/S3 contrasts (m = 8). The first submission described the dataset-level family inconsistently (m = 6 in the text, m = 2 in a table note) and reported Friedman statistics that did not match their p values; the values here are recomputed from the per-fold data.",
      ["Dataset", "Contrast", "N", "Mean diff.", "Raw p", "Holm p (dataset)", "Holm p (m = 8)", "d_z"], rows)
fm = pd.read_csv(f"{O}/friedman_means.csv")
rows = [[r.dataset, int(r.N), f"{r.chi2:.2f}", int(r.df), f"{r.p:.2g}", int(r.N_ss), f"{r.chi2_ss:.2f}", f"{r.p_ss:.2g}"] for _, r in fm.iterrows()]
table("Table S8b. Friedman tests over S0–S6, all usable learners and the shape-sensitive set.",
      ["Dataset", "N (all)", "χ²", "df", "p", "N (shape-sensitive)", "χ²", "p"], rows)

# S9 margin sensitivity
rv = pd.read_csv(f"{O}/revised_primary.csv")
h005 = holm(rv.tost_p_005.values); h02 = holm(rv.tost_p_02.values)
rows = [[r.dataset, r.contrast.replace("-", " − ").replace("S4Z", "S4+Z"), fp(a), fp(r.tost_holm), fp(b)] for (_, r), a, b in zip(rv.iterrows(), h005, h02)]
table("Table S9. Sensitivity of the equivalence conclusions to the margin δ (TOST, Holm adjustment over the 12 contrasts). Values below 0.05 support equivalence within ±δ.",
      ["Dataset", "Contrast", "δ = 0.005", "δ = 0.010 (primary)", "δ = 0.020"], rows)

# S10 metrics
rm = pd.read_csv(f"{O}/robust_metrics.csv")
nm = {"bacc_mean": "Balanced accuracy", "f1_mean": "Weighted F1", "auc_mean": "ROC-AUC"}
rows = [[nm[r.metric], r.dataset, r.contrast.replace("-", " − ").replace("S4Z", "S4+Z"), f"{r['mean']:+.4f}", f"{r.dz:+.2f}", fp(r.holm), fp(r.tost_holm)] for _, r in rm.iterrows()]
table("Table S10. Revised primary analysis repeated for other metrics (shape-sensitive set; Holm adjustment over the 12 contrasts within each metric; TOST margin 0.01 in the units of the metric).",
      ["Metric", "Dataset", "Contrast", "Mean diff.", "d_z", "Holm p (difference)", "Holm p (TOST)"], rows)

# S11 NB
nb = pd.read_csv(f"{O}/nadeau_bengio.csv")
rows = [[r.dataset, r.contrast.replace("-", " − ").replace("S4Z", "S4+Z"), r.classifier, f"{r['mean']:+.4f}", f"{r.t:+.2f}", f"{r.p:.3f}", f"{r.holm_within:.3f}"] for _, r in nb.iterrows()]
table("Table S11. Fold-level corrected resampled t-test (Nadeau & Bengio, 2003) for each shape-sensitive learner; 50 paired folds, variance correction factor 1/50 + 0.1/0.9. Holm adjustment within each dataset–contrast family.",
      ["Dataset", "Contrast", "Learner", "Mean diff.", "t", "p", "Holm p"], rows)

# S12 exploratory
ex = pd.read_csv(f"{O}/exploratory.csv")
rows = [[r.dataset, r.contrast.replace("-", " − ").replace("S4Z", "S4+Z"), int(r.N), f"{r['mean']:+.4f}", f"{r.raw_p:.4f}", f"{r.dz:+.2f}"] for _, r in ex.iterrows()]
table("Table S12. Exploratory contrasts on the shape-sensitive set (unadjusted Wilcoxon p values).", ["Dataset", "Contrast", "N", "Mean diff.", "p", "d_z"], rows)

# S13 negative control + scale by class
ng = pd.read_csv(f"{O}/negative_control.csv")
rows = [[r.dataset, r.contrast.replace("-", " − ").replace("S4Z", "S4+Z"), f"{r['mean']:+.4f}", f"{r.max_abs:.4f}", int(r.n_exact0), r.worst] for _, r in ng.iterrows()]
table("Table S13. Negative control: shape contrasts on the 11 monotone-invariant learners (class M).", ["Dataset", "Contrast", "Mean diff.", "Largest |diff.|", "Exactly zero (of 11)", "Learner with largest |diff.|"], rows)
sc = pd.read_csv(f"{O}/scale_by_class.csv")
cn = {"F": "F", "A": "A", "M": "M", "B": "Bernoulli NB"}
rows = [[r.dataset, cn[r["class"]], int(r.N), f"{r['mean']:+.4f}", f"{r['min']:+.4f}", f"{r['max']:+.4f}", "—" if not np.isfinite(r.p) else f"{r.p:.4f}"] for _, r in sc.iterrows()]
table("Table S14. Scale effect (S5 − S0 accuracy) by invariance class. Wilcoxon p values are given only for classes with more than five learners.", ["Dataset", "Class", "N", "Mean", "Min", "Max", "p"], rows)

# S15 masking full
mk = pd.read_csv(f"{O}/masking.csv")
rows = []
for _, r in mk.iterrows():
    cs = [s for s in ["S0", "S1", "S2", "S3", "S4", "S5", "S6"] if np.isfinite(r.get("mean_" + s, np.nan))]
    means = "; ".join(f"{s} {r['mean_'+s]:.4f} ({int(r['rank_'+s])})" for s in cs)
    rows.append([r.dataset, r["mode"], "—" if not np.isfinite(r.N) else int(r.N), "—" if not np.isfinite(r.chi2) else f"{r.chi2:.2f}", "—" if not np.isfinite(r.p) else f"{r.p:.3g}", means])
table("Table S15. Condition means (rank) under each masking policy, all learners. audit: complete blocks; majority: failed folds receive the majority-class proportion; zero: error_score = 0; pairwise: each condition averaged over its own available learners (skip-NA).",
      ["Dataset", "Policy", "Blocks", "Friedman χ²", "p", "Condition means (rank)"], rows)

# S16-S19 dispersion
for k, ds in enumerate(DS):
    order = [s for s in ["S0", "S1", "S2", "S3", "S4", "S4Z", "S5", "S6"] if s in conds(ds)]
    def sd(c, s):
        v = R[ds][c].get(C[s]); return np.nan if v is None else v["acc_fold_sd_mean"]
    rows = [[c] + [f4(sd(c, s)) for s in order] for c in ALL]
    table(f"Table S{16+k}. {LAB[ds]}: standard deviation of accuracy across the ten folds of each seed, averaged over five seeds.", ["Learner"] + [s.replace("S4Z", "S4+Z") for s in order], rows)

# S20-S23 other metrics
for k, ds in enumerate(DS):
    order = [s for s in ["S0", "S1", "S2", "S3", "S4", "S4Z", "S5", "S6"] if s in conds(ds)]
    rows = []
    for c in ALL:
        for key, nmm in [("bacc_mean", "Bal. acc."), ("f1_mean", "Weighted F1"), ("auc_mean", "AUC")]:
            vals = []
            for s in order:
                v = R[ds][c].get(C[s]); vals.append(f4(np.nan if v is None else v[key]))
            rows.append([c if key == "bacc_mean" else "", nmm] + vals)
    table(f"Table S{20+k}. {LAB[ds]}: balanced accuracy, weighted F1 and ROC-AUC. AUC uses predicted probabilities where available and the decision function otherwise.", ["Learner", "Metric"] + [s.replace("S4Z", "S4+Z") for s in order], rows)

# S24 sign conventions
P("# Notes on conventions"); P()
P("Differences are always condition minus reference, so positive values favour the condition named first. The standardized mean difference is d_z = mean(d)/sd(d) over paired learners. Holm adjustment follows Holm (1979). The Bayesian signed-rank test follows Benavoli et al. (2017) with a Dirichlet-process prior of strength 0.5 placed at zero and 20,000 posterior samples; P(ROPE) is the posterior probability that the region of practical equivalence (±0.01) is the most probable of the three regions. The majority-class fallback assigns each failed fold the majority-class proportion of the dataset, which a stratified most-frequent dummy predictor attains to within one test record.")
open(SP + '/work/ms/supplement.md', 'w').write("\n".join(L))
print(len(L))
