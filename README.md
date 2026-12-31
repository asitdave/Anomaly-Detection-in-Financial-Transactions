# Credit-card fraud detection

Ranks card transactions so a small review team catches as much fraud value as possible. Built on the public
[ULB dataset](https://www.openml.org/d/1597): 284,807 real transactions over two days in 2013, 492 of them fraud.

**Main findings**

- **XGBoost ranks fraud best.** It beats logistic regression in all five time windows tested: average PR-AUC 0.76
  vs 0.67, difference +0.085 (95% interval +0.045 to +0.127).
- **Alerts should follow review capacity, not a cost-based cut-off.** A cut-off learned at night raised 411 alerts
  the next morning and lost €801. With cost-based cut-offs, XGBoost and logistic regression save about the same.
- **With a fixed budget** of 62 reviews per 6 hours, XGBoost saves €21,632 of the €34,768 at risk (62%). Budgets of
  40 to 125 give €20,300 to €21,600. The lead over logistic regression in euros is still uncertain.
- **Class weighting, SMOTE and an added anomaly score** made no measurable difference to the ranking.

## Read the project

| Notebook | Question |
|---|---|
| [1. Data](notebooks/01_eda_data_validation.ipynb) | Can we trust the data, and is there a signal? |
| [2. Models](notebooks/02_modeling_evaluation.ipynb) | Which model catches the most fraud for the review effort? |
| [3. Explainability](notebooks/03_explainability_production.ipynb) | Why does it flag, and would it hold up in production? |

## Method

- **Data:** 1,081 exact duplicate rows are dropped, leaving 283,726 transactions and 473 frauds. Features are the 28
  anonymised PCA components, log amount and hour of day.
- **Split by time:** train on the first 70% (366 frauds), choose on the next 15% (55), report on the last 15% (52).
- **Five-window test:** consecutive 6-hour windows with 256 frauds, each using a model trained and tuned only on
  earlier data.
- **Metric:** PR-AUC, where a random ranking scores the fraud rate (0.001). ROC-AUC flatters weak models here:
  Isolation Forest gets 0.93 with a PR-AUC of 0.04.
- **Money:** a review costs €5 (our assumption), a missed fraud costs its amount, a caught fraud costs nothing more.

## Results on the held-out evening

42,561 transactions, 52 frauds, €6,169 at risk. Cut-offs minimise cost on validation.

| model | test PR-AUC [95% CI] | ROC-AUC | precision | recall | F1 | alerts | TP / FP / FN | net savings € | CV PR-AUC (train) |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| Amount rule | 0.002 [0.001, 0.004] | 0.42 | 0.005 | 0.04 | 0.01 | 402 | 2 / 400 / 50 | 592 | – |
| Single-feature rule (−V17) | 0.523 [0.376, 0.671] | 0.77 | 0.69 | 0.52 | 0.59 | 39 | 27 / 12 / 25 | 1,967 | – |
| Logistic Regression | 0.693 [0.564, 0.841] | 0.977 | 0.63 | 0.73 | 0.68 | 60 | 38 / 22 / 14 | 3,249 | 0.705 ± 0.050 |
| Isolation Forest (unlabelled) | 0.055 [0.034, 0.092] | 0.944 | 0.08 | 0.52 | 0.14 | 338 | 27 / 311 / 25 | 752 | – |
| Isolation Forest (non-fraud) | 0.039 [0.025, 0.063] | 0.935 | 0.06 | 0.42 | 0.10 | 381 | 22 / 359 / 30 | 527 | 0.202 ± 0.022 |
| **XGBoost (chosen)** | **0.755 [0.643, 0.858]** | 0.977 | **0.81** | **0.75** | **0.78** | 48 | 39 / 9 / 13 | **3,556** | 0.843 ± 0.042 |
| XGBoost, `scale_pos_weight` | 0.752 [0.636, 0.858] | 0.975 | 0.75 | 0.75 | 0.75 | 52 | 39 / 13 / 13 | 3,536 | 0.861 ± 0.039 |
| XGBoost, SMOTE | 0.750 [0.640, 0.855] | 0.977 | 0.81 | 0.73 | 0.77 | 47 | 38 / 9 / 14 | 3,561 | 0.772 ± 0.048 |
| XGBoost + IF score (hybrid) | 0.763 [0.654, 0.867] | 0.980 | 0.78 | 0.75 | 0.76 | 50 | 39 / 11 / 13 | 3,546 | 0.853 ± 0.046 |

- XGBoost was chosen on validation PR-AUC (0.872). Its lead over logistic regression on this evening alone is not
  conclusive: +0.063, interval -0.008 to +0.143.
- The €3,556 saving is uncertain (interval €1,079 to €7,217), because two frauds hold 42% of the value.
- Isolation Forest needs no labels and works at night and on the first morning (PR-AUC 0.40 to 0.55), but not in the
  validation and test hours.
- Flagging large amounts is about as good as chance: the median fraud is €9.82, against €22.00 for legitimate payments.
- Class weighting and SMOTE distort probabilities. Plain XGBoost expects 50 frauds against 52 actual, SMOTE expects 788.

All numbers are in [`reports/metrics.json`](reports/metrics.json), figures in [`reports/figures/`](reports/figures).

## Limitations

- **Two days of data.** Nothing here shows performance on other days, and some inputs already shift between day one
  and day two.
- **Few frauds,** so savings in euros are imprecise.
- **Anonymised features** rule out readable reasons for an alert and customer-history features. The provider also
  fitted the PCA on the full dataset, a small leak that affects all models.
- **Simple cost model:** it ignores the harm of false alarms to customers.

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
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

The run takes about 7 minutes. Use this environment: XGBoost gives slightly different numbers in other versions
(3.2.0 raised 44 alerts instead of 48 on the held-out evening, with the same PR-AUC).

Code is in `src/`. `legacy/` holds the first version of the project and [why it was replaced](legacy/README.md).
