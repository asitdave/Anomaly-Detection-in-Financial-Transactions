# Credit-Card Fraud Detection — supervised, unsupervised and hybrid models on real data

A fraud-detection pipeline on the public **ULB credit-card fraud dataset**. Evaluation goes forward in
time, the threshold is chosen from a cost model, test metrics come with bootstrap confidence intervals,
SHAP explanations are included, and there are notes on running it in production.

> The first version of this repository (synthetic 1,000-row data, circular labels, inverted class weight)
> is kept in [`legacy/`](legacy/README.md) with a write-up of what was wrong with it. Its numbers should
> not be used.

## Problem

Card issuers have to decide, for every authorisation, whether a transaction is fraudulent. Fraud is rare
(about 1 in 580 transactions here). Each alert costs analyst time, and each missed fraud costs money. The
goal is a ranked alert queue that catches as much fraud value as possible within a review budget.

## Data

| | |
|---|---|
| Source | ULB Machine Learning Group / Worldline, Dal Pozzolo et al. (2015); [OpenML 1597](https://www.openml.org/d/1597) |
| Size | 284,807 transactions over 48 h (Sept 2013), 492 frauds (0.173%) |
| Features | `V1`–`V28` (PCA of confidential raw features), `Amount` (EUR), `Time` (s since first txn) |
| Download | `python -m src.download_data`: fetches the ARFF and checks the OpenML MD5 (`178bcf9b…`), the row count (284,807), the fraud count (492) and the schema |
| Data checks | no nulls/inf, all features float, non-negative amounts, time sorted; **1,081 exact duplicate rows** (19 frauds) were **dropped**, leaving 283,726 rows and 473 frauds. The reason: identical timestamp plus 28 PCA values is a double-logged record, and keeping duplicates leaks rows across CV folds |

**Split (chronological on `Time`, mimicking production):**

| split | rows | frauds | fraud rate | window |
|---|---:|---:|---:|---|
| train | 198,607 | 366 | 0.184% | 0 – 36.9 h |
| validation | 42,558 | 55 | 0.129% | 36.9 – 42.0 h |
| test | 42,561 | 52 | 0.122% | 42.0 – 48.0 h |

The scaler, SMOTE and Isolation Forest are fit on train only. Validation is used for early stopping,
model and variant selection, and the threshold. Test is scored once. Stratified 5-fold CV on train
measures variance.

**Features:** `V1`–`V28`, `log(1+Amount)`, and hour-of-day as sin/cos. Raw `Time` is excluded because it
is monotone in the split variable.

## Approach

| family | model | notes |
|---|---|---|
| Baselines | Amount rule; best single-feature rule (−V17, selected on train); Logistic Regression | LR: standardised features, `class_weight="balanced"` |
| Unsupervised | Isolation Forest (300 trees), fit on train non-fraud; also on all train rows ("unlabelled") | Labels are used only for evaluation. Use case: cold start / novel patterns |
| Supervised | XGBoost × {no re-weighting, `scale_pos_weight = neg/pos ≈ 541`, SMOTE 1:10 on train only} | Same 15 random hyper-parameter configs per variant, early stopping on validation PR-AUC (patience 100); pick by validation PR-AUC |
| Hybrid | XGBoost + Isolation-Forest score as a feature | Out-of-fold IF scores on train to avoid leakage; same hyper-parameters as the selected XGBoost |

**Metrics.** The primary metric is **PR-AUC** (`average_precision_score`). Its no-skill value equals the
fraud rate (0.0012). Accuracy is 99.88% for a model that never flags anything, and ROC-AUC is inflated by
the large number of easy negatives. In this project the Isolation Forest has ROC-AUC 0.93 but PR-AUC 0.04.
Also reported: ROC-AUC, Brier score, precision/recall/F1 and the confusion matrix at the threshold,
precision@k, alerts/day, and 1,000-resample bootstrap 95% CIs (paired for model comparisons).

**Cost model and threshold.** Each alert costs €5 of review. A missed fraud costs its amount. A caught
fraud is assumed blocked. For each model the threshold that minimises total cost on **validation** is
frozen and applied to test. "Net savings" means fraud value prevented minus review cost, compared with
having no model, where all fraud is lost.

## Results (test set: last ≈ 6 h, 42,561 transactions, 52 frauds, €6,169 fraud value)

| model | test PR-AUC [95% CI] | ROC-AUC | precision | recall | F1 | alerts | TP / FP / FN | net savings € | CV PR-AUC (train) |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| Amount rule | 0.002 [0.001, 0.004] | 0.42 | 0.005 | 0.04 | 0.01 | 402 | 2 / 400 / 50 | 592 | – |
| Single-feature rule (−V17) | 0.523 [0.376, 0.671] | 0.77 | 0.69 | 0.52 | 0.59 | 39 | 27 / 12 / 25 | 1,967 | – |
| Logistic Regression | 0.693 [0.564, 0.841] | 0.977 | 0.63 | 0.73 | 0.68 | 60 | 38 / 22 / 14 | 3,249 | 0.705 ± 0.050 |
| Isolation Forest (unlabelled) | 0.055 [0.034, 0.092] | 0.944 | 0.08 | 0.52 | 0.14 | 338 | 27 / 311 / 25 | 752 | – |
| Isolation Forest (non-fraud) | 0.039 [0.025, 0.063] | 0.935 | 0.06 | 0.42 | 0.10 | 381 | 22 / 359 / 30 | 527 | 0.202 ± 0.022 |
| **XGBoost, no re-weighting (champion)** | **0.755 [0.643, 0.858]** | 0.977 | **0.81** | **0.75** | **0.78** | 48 | 39 / 9 / 13 | **3,556** | 0.843 ± 0.042 |
| XGBoost, `scale_pos_weight` | 0.752 [0.636, 0.858] | 0.975 | 0.75 | 0.75 | 0.75 | 52 | 39 / 13 / 13 | 3,536 | 0.861 ± 0.039 |
| XGBoost, SMOTE | 0.750 [0.640, 0.855] | 0.977 | 0.81 | 0.73 | 0.77 | 47 | 38 / 9 / 14 | 3,561 | 0.772 ± 0.048 |
| XGBoost + IF score (hybrid) | 0.763 [0.654, 0.867] | 0.980 | 0.78 | 0.75 | 0.76 | 50 | 39 / 11 / 13 | 3,546 | 0.853 ± 0.046 |

The champion was chosen by **validation** PR-AUC (0.872). Its chosen hyper-parameters are
`max_depth=6, learning_rate=0.1, subsample=0.6, colsample_bytree=0.9, min_child_weight=1, reg_lambda=5, gamma=1`,
with 37 trees after early stopping. Every number above is in [`reports/metrics.json`](reports/metrics.json),
and the table is also in [`reports/results_table.csv`](reports/results_table.csv).

**What the results show:**
- **Champion in business terms:** 48 alerts in 6 h (about 190/day), 39 of 52 frauds caught, and **€3,556 of
  €6,169 saved (58%)** after €240 of review cost. That is about €310 more than logistic regression and about
  €2,960 more than the amount rule. The 13 missed frauds account for €2,372.
- **Alert budget (precision@k):** the top 25 scores (≈100 alerts/day) are 100% fraud (48% recall). At ≈250
  alerts/day precision is 0.63 and recall 0.75.
- **XGBoost vs LR:** +0.063 PR-AUC. The paired bootstrap 95% CI is [−0.008, +0.143], so this is suggestive
  but not conclusive with 52 positives.
- **Imbalance handling made no significant difference to ranking.** All three variants are within ±0.01
  PR-AUC and their paired CIs include 0. What it changes is **calibration**: test Brier is 0.00041 with no
  re-weighting, 0.00068 with `scale_pos_weight` and 0.0022 with SMOTE. Re-weighted scores are rankings,
  not probabilities.
- **The hybrid gave no reliable gain:** −0.006 on validation, +0.008 on test, paired CI [−0.003, +0.024].
  It is not adopted.
- **The amount rule is worse than random** (median fraud is €9.82 vs €22.00 for legitimate transactions).
  A single PCA component already reaches PR-AUC 0.52.
- **Amount-aware decision rule** (isotonic-calibrated p × amount > €5): savings are similar (€3,500), but
  recall is 0.33 because it deliberately ignores frauds worth less than the review cost.
- **Validation → test drop** (0.87 → 0.75) comes from validation being used for selection, from the fraud
  rate falling over time, and from small samples.
- **SHAP:** the top features are V4, V12, V14 and V10. The highest-scoring false positive is the largest
  transaction in the dataset (€25,691).
- **Drift:** feature PSI from train to test is large for the hour features and for V1/V3, because the test
  window covers night hours only. Model-score PSI is 0.006, so the score is stable.

Figures are in [`reports/figures/`](reports/figures): class balance, amount and time distributions, effect
sizes, the split timeline, the variant search, the validation cost curve, PR/ROC curves, test PR-AUC CIs,
calibration, the confusion matrix, SHAP summary and three local waterfalls, and PSI.

## Repository layout

```
src/
  config.py          seed (42), paths, split fractions, cost assumptions
  download_data.py   reproducible download + MD5 / row-count / schema verification
  data.py            validation checks, de-duplication, chronological split
  features.py        feature construction (stateless)
  models.py          rules, LR, Isolation Forest (+ out-of-fold scores), XGBoost variants + search, CV
  evaluation.py      PR-AUC/ROC, thresholded metrics, cost model & optimal threshold, bootstrap CIs, PSI
notebooks/
  01_eda_data_validation.ipynb        data checks, duplicates, EDA, split
  02_modeling_evaluation.ipynb        all models, thresholds, test evaluation -> reports/metrics.json
  03_explainability_production.ipynb  SHAP, PSI drift, production notes
  build_notebooks.py                  source of the notebooks (regenerates them)
reports/  metrics.json, data_report.json, results_table.csv, figures/
legacy/   superseded first version + explanation
```

## Reproduce

```bash
conda env create -f environment.yml
```
```bash
conda activate fraud-ulb
```
```bash
python -m src.download_data
```
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_data_validation.ipynb notebooks/02_modeling_evaluation.ipynb notebooks/03_explainability_production.ipynb
```

`requirements.txt` pins every package and was tested with Python 3.12. On macOS, xgboost needs an OpenMP
runtime, which `environment.yml` provides through conda-forge `llvm-openmp` (with plain pip, run
`brew install libomp` instead). The full run takes about 10 minutes on an 8-core laptop. With seed 42
the results are deterministic.

## Production considerations (details in notebook 03)

- **Scoring:** real-time, inside the authorisation path. Model inference is under 1 ms; the latency budget
  goes to fetching velocity and profile features from an online feature store, using the same feature code
  as training. Batch scoring is used for back-testing, challenger models and the novelty (Isolation Forest)
  queue.
- **Monitoring:** PSI on features and on the score, alert volume and rate, and precision of reviewed
  alerts. Recall and PR-AUC are only known after **chargeback label delay** (weeks to 90+ days), so they
  are tracked on matured cohorts.
- **Retraining:** monthly on a rolling window with matured labels, plus triggers on drift or a precision
  drop. New models run as challengers in shadow mode first. Model, data snapshot and threshold are
  versioned together.
- **Feedback loop:** only flagged transactions get reviewed, so labels are biased toward what the model
  already catches. A random sample of unflagged transactions is reviewed, and the unsupervised score stays
  in the loop.
- **Fairness / GDPR:** no protected attributes or proxies, and error rates are compared across segments.
  Fraud prevention is a legitimate interest, but data minimisation applies, Art. 22 requires human review
  of significant automated decisions, a DPIA is needed, and reason codes back up explanations.

## Limitations

- **Small evaluation sets:** 55 validation and 52 test frauds give wide CIs (±0.1 PR-AUC). Most
  model-to-model differences are not statistically resolvable.
- **Two days of data:** there is no weekly seasonality and no real out-of-time period. The validation and
  test windows cover only evening and night, and the fraud rate changes across the split.
- **PCA features:** these are anonymous, so there are no business-readable reason codes. The PCA was also
  fit by the data provider on the full dataset, which slightly leaks future information into all models
  equally. Customer, merchant and device identifiers are missing, so velocity and behavioural features
  (usually the strongest signals) cannot be built.
- **Simplified cost model:** a fixed €5 review cost, full recovery of caught fraud, and no cost for
  customer friction from false positives.
- **Validation reuse:** validation was used for early stopping, 45 search trials and thresholds, so
  validation scores are optimistic. The test set was not used for any decision.
