# Failure Masking and Scale Control in Tabular Preprocessing Benchmarks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22883006.svg)](https://doi.org/10.5281/zenodo.22883006)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](repo/LICENSE)

Replication package for the article of the same name. This repository is
permanently archived at https://doi.org/10.5281/zenodo.22883006.

The benchmark covers four public tabular datasets, 25 classifiers and eight
preprocessing conditions, evaluated under stratified ten-fold cross-validation
repeated over five seeds. Every scheduled fit and evaluation attempt is logged,
including the ones that fail.

| Component | Scheduled attempts |
|---|---|
| Base benchmark, conditions S0 to S6 | 33,750 |
| Added condition S4+Z, standardized quantile mapping | 5,000 |
| **Total** | **38,750** |

The base benchmark omits the degree-2 polynomial condition on Wisconsin Breast
Cancer, where the expansion produces 495 features for 569 observations, which is
why the first figure is not a round multiple.

---

## Preprocessing conditions

| Code | Condition | Alters scale | Alters shape |
|---|---|---|---|
| S0 | Raw features | no | no |
| S1 | Polynomial expansion, degree 2 | no | no |
| S2 | Box-Cox with training-derived positivity shift | yes | yes |
| S3 | Yeo-Johnson | yes | yes |
| S4 | Quantile mapping to a normal distribution | partly | yes |
| S4+Z | Quantile mapping followed by z-score standardization | yes | yes |
| S5 | Z-score standardization | yes | no |
| S6 | Robust scaling, median and interquartile range | yes | no |

S5 is the scale-only control. S2, S3 and S4+Z are the scale-controlled shape
transformations: their outputs are standardized with training-partition
statistics, so a contrast against S5 isolates distributional shape. S4 is
retained without standardization because the diagnostic that motivates S4+Z is
itself a result: rank-to-normal mapping does not impose unit variance when
features contain tied values.

---

## Layout

```
repo/              base benchmark (conditions S0 to S6)
  reproduce.py       experiment, analysis, figures, tables
  requirements.txt   pinned library versions
  results_v2/        per-fold results, four datasets
  tables/            aggregated tables from the base benchmark
  figs/              figures from the base benchmark
  LICENSE            MIT

revision_code/     revised analysis and the added condition
  common.py          dataset loaders and the S4+Z transformation
  run_s4z.py         runs the S4+Z condition
  analysis.py        revised analysis over all eight conditions
  robust.py          balanced accuracy, weighted F1, AUC
  figures.py         Figures 1 to 4 of the article
  make_supp.py       supplementary tables
  tool_probe.py      how scikit-learn reports failures inside CV helpers
  qda_probe.py       version dependence of the QDA failures
  s4diag.py          quantile-mapping scale diagnostics

work/              intermediate and final outputs
  s4z_*.json         per-fold results for the S4+Z condition
  out/               tables used in the article and the supplement

figures/           Figures 1 to 4 as submitted, EPS and PNG
```

---

## Data

The datasets are not redistributed. Three files must be obtained from their
original sources; the fourth ships with scikit-learn.

| Dataset | Source |
|---|---|
| Sylhet | UCI Early Stage Diabetes Risk Prediction |
| PIMA | PIMA Indians Diabetes Database |
| Heart Disease | Cleveland Heart Disease, redistributed CSV variant |
| Wisconsin Breast Cancer | `sklearn.datasets.load_breast_cancer` |

Place the three files in a `data/` folder beside `repo/` and `revision_code/`,
under the names the loaders expect:

| Dataset | Expected path |
|---|---|
| Sylhet | `data/sylhet_diabetes.csv` |
| PIMA | `data/pima_diabetes.csv` |
| Heart Disease | `data/heart_disease.csv` |

The base benchmark in `repo/reproduce.py` reads the same three datasets under
the names in its own `DATA` dictionary, set at the top of that file. Either
rename the files or adjust the dictionary; the loaders are otherwise identical.

**Note on the Heart Disease file.** In the redistributed variant used here, the
label coded as 1 occurs in 165 of 303 records, whereas the source database
records disease presence in 139. The two encodings are reversed relative to one
another. Every quantity reported is invariant to a global relabelling of a
binary target, so no result is affected, but the provenance is stated so that
the class proportions can be reconciled with the original description.

---

## Running

Set `SBS_ROOT` to the directory that contains `repo/`, `revision_code/`,
`work/` and the data folder, then run in order:

```bash
export SBS_ROOT=/path/to/this/package

cd $SBS_ROOT/repo
pip install -r requirements.txt
python reproduce.py run                 # base benchmark, writes results_v2/*.json

cd $SBS_ROOT/revision_code
python run_s4z.py . Sylhet              # repeat for PIMA, BreastCancer, HeartDisease
python analysis.py                      # revised analysis over all eight conditions
python robust.py                        # additional metrics
python figures.py                       # Figures 1 to 4
python make_supp.py                     # supplementary tables
python tool_probe.py                    # failure reporting behaviour
python qda_probe.py                     # run under scikit-learn 1.5.2 and again under 1.8.0
python s4diag.py .                      # quantile-mapping scale diagnostics
```

`repo/results_v2/` and `work/` are included, so the analysis, figures and tables
can be regenerated without repeating the experiment. A full run of the base
benchmark is about ninety minutes on a single core.

`qda_probe.py` is the exception: it must be run twice, under two different
scikit-learn versions, because the behaviour it reports is the difference
between them.

---

## What the outputs contain

| File | Contents |
|---|---|
| `work/out/prespecified.csv` | The pre-specified contrasts, with Holm correction within each dataset and across the eight primary comparisons |
| `work/out/revised_primary.csv` | Primary analysis restricted to classifiers that can respond to distributional shape |
| `work/out/masking.csv` | The same analysis under four failure-handling modes: audit, majority, zero, pairwise |
| `work/out/failures.csv` | Every cell containing a failed or degenerate fold |
| `work/out/friedman_means.csv` | Condition means and omnibus statistics |
| `work/out/robust_metrics.csv` | Balanced accuracy, weighted F1 and AUC |
| `work/out/scale_by_class.csv` | Post-transformation mean and variance by condition |
| `work/out/negative_control.csv` | Contrasts on classifiers provably invariant to the manipulation |
| `work/out/exploratory.csv` | Post-hoc results, identified after restricting to shape-sensitive classifiers |
| `work/out/nadeau_bengio.csv` | Variance-corrected comparisons for repeated cross-validation |

---

## Design decisions that affect interpretation

**Failures are recorded, not absorbed.** A transformation exception, a failed
fit and a successful fit that predicts a single class are three distinct events
and are stored separately. A fold that failed contributes no number; a cell in
which every fold failed is reported as missing and never as a value. The
`masking.csv` table shows what the same analysis produces when those failures
are instead replaced by a constant score.

**Box-Cox positivity.** The transformation is applied after a shift estimated on
the training fold, `x - min(x_train) + 1e-6`, applied unchanged to the held-out
fold. Clipping non-positive values to a small constant collapses every value
below the threshold onto a single point and is not used.

**Quantile mapping is not variance-standardized.** The rank-to-normal mapping
carries no guarantee of zero mean and unit variance, and the departure is
substantial when features contain many tied values. S4+Z adds the missing
standardization step; `s4diag.py` produces the diagnostic.

**Version dependence.** The quadratic discriminant analysis failures reported in
the article occur in every fold under scikit-learn 1.8.0 and complete without
warning under 1.5.2. `qda_probe.py` isolates this.

**Excluded from the panel.** A Gaussian mixture model was removed: resolving its
cluster-to-class assignment would require the evaluation labels, which are not
available at prediction time.

---

## Reproducibility

Base results were produced with the versions pinned in `repo/requirements.txt`.
Default behaviour in these libraries changes between releases, which is itself
one of the findings, so a different environment may shift results. Seeds are
fixed at `SEEDS = [42, 43, 44, 45, 46]`, and every estimator that accepts
`random_state` receives the seed of its cross-validation repetition. The
`n_jobs` settings affect runtime only.

---

## Citation

If you use this code or the results, please cite the archived package:

> Demir, M. (2026) Replication package for: Failure Masking and Scale
> Control in Tabular Preprocessing Benchmarks, version 1.1.0 [Computer
> software]. Zenodo. https://doi.org/10.5281/zenodo.22883006

The accompanying article is currently under review. This entry will be
updated with the article reference once it is published.

## License

MIT. See `repo/LICENSE`.
