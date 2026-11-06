# Legacy version (superseded)

This folder keeps the first version of the project for transparency. **Its results should not be
quoted.** It was replaced by the pipeline in `src/` + `notebooks/`, which uses the real ULB credit-card
fraud dataset. Problems found when auditing it:

| Problem | Where | Why it invalidates the results |
|---|---|---|
| **Trivially separable synthetic data.** 1,000 rows from a tutorial generator with 20 injected anomalies whose amount is ~3× normal. | `data/transaction_anomalies_dataset.csv` | The one-line rule `Transaction_Amount > 2000` matches the labels on 998/1,000 rows, so any model looks excellent ("~99% accuracy") and nothing is learned about real fraud. |
| **Circular labels.** The "supervised" target was written by the Isolation Forest notebook itself. | `unsupervised_notebook.ipynb` → `data/supervised_transaction_anomalies_dataset.csv` → `supervised_notebook.ipynb` | The supervised model learns to imitate the Isolation Forest, not to detect fraud; its scores measure agreement with another model. |
| **Inverted `scale_pos_weight`.** XGBoost used `scale_pos_weight=0.02` (pos/neg). | `supervised_notebook.ipynb` | It should be ≈ neg/pos (~49 there, ~541 on the ULB data). The inverted value down-weights the rare class further; anomaly recall was 0. |
| **SMOTE misuse.** SMOTE fed to an unsupervised Isolation Forest (v1), and stacked with class weighting in the supervised notebook. | both notebooks | Isolation Forest does not use labels, so oversampling only adds synthetic points to the "normal" density; combining SMOTE and re-weighting double-corrects the imbalance. |
| **Unreliable evaluation.** Unstratified split leaving 4 positives in test, no cross-validation, PR-AUC computed with the trapezoidal `auc()` on the PR curve, accuracy as the headline metric. | `supervised_notebook.ipynb` | Metrics on 4 positives have huge variance; trapezoidal PR-AUC is optimistic (use `average_precision_score`); accuracy is ~98% for a model that never flags anything. |
| **Stale README** claiming ~99% accuracy and strong recall. | old `README.md` | Not supported by the notebooks. |

Files: `unsupervised_notebook.ipynb`, `supervised_notebook.ipynb`, `noteboook.html` (HTML export of the
first notebook), `data/*.csv` (synthetic data and the circularly labelled copy).
