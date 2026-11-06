"""Generates the three analysis notebooks from the cell definitions below.
The notebooks are thin: logic lives in src/. Regenerate + execute with:

    python notebooks/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

SETUP = """\
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from src import config, data, features, models, evaluation as ev

np.random.seed(config.SEED)
config.FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

def savefig(name):
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()
"""

# =========================================================================== 01
NB1 = [
("md", """# 01 · Data validation and exploratory analysis

**Dataset:** ULB / Worldline credit-card fraud data (Dal Pozzolo et al., 2015), OpenML id 1597.
284,807 card transactions by European cardholders over two days in September 2013, 492 labelled frauds.
`V1`–`V28` are PCA components of confidential original features; only `Time` (seconds since the first
transaction) and `Amount` (EUR) are raw. `Class` = 1 for fraud.

This notebook (1) runs hard data-quality checks, (2) decides how to treat duplicates,
(3) explores class balance, `Amount`, `Time` and fraud vs non-fraud differences, and
(4) defines the chronological train / validation / test split used by every model."""),
("code", SETUP),
("md", "## 1. Load and validate\n`data.validate` raises on schema, dtype, null, infinite, negative-amount or unsorted-time problems and returns facts for the report."),
("code", """raw = data.load_raw()
checks = data.validate(raw)
display(raw.head())
print(raw.dtypes.value_counts().to_string())
pd.Series(checks)"""),
("md", """## 2. Duplicates

There are **1,081** exact duplicate rows (all 31 columns identical, including `Time` to the second and
all 28 PCA values); 19 of them are frauds, and no duplicate group has conflicting labels.

**Decision: drop exact duplicates (keep the first occurrence).** Identical timestamp + 28 continuous
PCA values + amount is far more likely to be a double-logged record than two independent purchases.
Keeping them would (a) put the same row into both training and held-out folds of random cross-validation,
inflating CV scores, and (b) silently up-weight those transactions. The cost is small (0.38% of rows).
In production this would be raised with the data owner — a real card-present double swipe has a
different timestamp or authorisation id, which this anonymised extract does not expose."""),
("code", """dup_mask = raw.duplicated(keep="first")
print(f"duplicate rows: {dup_mask.sum():,}  (frauds among them: {raw.loc[dup_mask, 'Class'].sum()})")
df = data.deduplicate(raw)
print(f"after de-duplication: {len(df):,} rows, {df.Class.sum()} frauds ({df.Class.mean():.4%})")"""),
("md", "## 3. Class balance\nFraud is ~0.17% of transactions: a model that predicts *never fraud* is 99.83% accurate, which is why accuracy is useless here."),
("code", """counts = df.Class.value_counts().rename({0: "legit", 1: "fraud"})
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(counts.index, counts.values, color=["#4c72b0", "#c44e52"])
ax.set_yscale("log"); ax.set_ylabel("transactions (log scale)")
for i, v in enumerate(counts.values):
    ax.text(i, v * 1.15, f"{v:,}", ha="center")
ax.set_title(f"Class balance - fraud rate {df.Class.mean():.3%}")
savefig("01_class_balance")"""),
("md", "## 4. Amount\nFraudulent amounts are *not* larger on average — the median fraud is smaller than the median legitimate transaction (card testing with small amounts is a known pattern). A naive 'flag big transactions' rule should therefore perform poorly; we test that in notebook 02."),
("code", """amt = df.groupby("Class").Amount.describe(percentiles=[.25, .5, .75, .95, .99]).rename(index={0: "legit", 1: "fraud"})
display(amt)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for c, col, lab in [(0, "#4c72b0", "legit"), (1, "#c44e52", "fraud")]:
    axes[0].hist(np.log1p(df.loc[df.Class == c, "Amount"]), bins=60, density=True, alpha=.55, color=col, label=lab)
axes[0].set_xlabel("log(1 + Amount EUR)"); axes[0].set_ylabel("density"); axes[0].legend(); axes[0].set_title("Amount distribution by class")
sns.boxplot(data=df, x="Class", y="Amount", ax=axes[1], showfliers=False, palette=["#4c72b0", "#c44e52"])
axes[1].set_xticks([0, 1], ["legit", "fraud"]); axes[1].set_title("Amount (outliers hidden)")
savefig("01_amount_by_class")
print(f"zero-amount transactions: {(df.Amount == 0).sum():,} (frauds: {((df.Amount == 0) & (df.Class == 1)).sum()})")"""),
("md", "## 5. Time\n`Time` covers two days. Volume has a strong day/night cycle and the **fraud rate is highest at night**, when legitimate volume is low. We therefore encode hour-of-day cyclically (sin/cos) instead of using raw `Time`, which is monotone and would not generalise to a future period."),
("code", """d = df.assign(hour_abs=(df.Time // 3600).astype(int))
by_h = d.groupby("hour_abs").agg(n=("Class", "size"), frauds=("Class", "sum"))
by_h["fraud_rate"] = by_h.frauds / by_h.n
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.bar(by_h.index, by_h.n, color="#9fb7d9", label="transactions / hour")
ax.set_xlabel("hours since first transaction"); ax.set_ylabel("transactions")
ax2 = ax.twinx(); ax2.plot(by_h.index, 100 * by_h.fraud_rate, color="#c44e52", marker="o", ms=3, label="fraud rate %")
ax2.set_ylabel("fraud rate (%)"); ax2.grid(False)
ax.set_title("Volume and fraud rate per hour")
fig.legend(loc="upper right", bbox_to_anchor=(.9, .88))
savefig("01_time_volume_fraud_rate")"""),
("md", "## 6. Fraud vs non-fraud on the PCA features\nStandardised mean difference (Cohen's d) per feature, then the distributions of the most separating ones. Several components (V14, V4, V12, V11, V10, ...) shift by more than 2 standard deviations for frauds, so the supervised problem is learnable but not trivially separable on one axis."),
("code", """g = df.groupby("Class")
pooled_sd = np.sqrt((g[config.PCA_COLS + ["Amount"]].var().loc[0] + g[config.PCA_COLS + ["Amount"]].var().loc[1]) / 2)
cohen_d = ((g[config.PCA_COLS + ["Amount"]].mean().loc[1] - g[config.PCA_COLS + ["Amount"]].mean().loc[0]) / pooled_sd).sort_values(key=abs, ascending=False)
fig, ax = plt.subplots(figsize=(11, 3.6))
cohen_d.plot.bar(ax=ax, color=np.where(cohen_d > 0, "#c44e52", "#4c72b0"))
ax.set_ylabel("Cohen's d (fraud - legit)"); ax.set_title("Standardised mean difference per feature")
savefig("01_feature_effect_sizes")
top = cohen_d.index[:6]
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for ax, c in zip(axes.ravel(), top):
    for k, col in [(0, "#4c72b0"), (1, "#c44e52")]:
        sns.kdeplot(df.loc[df.Class == k, c].clip(-30, 30), ax=ax, fill=True, alpha=.35, color=col, common_norm=False, label=["legit", "fraud"][k])
    ax.set_title(f"{c}  (d = {cohen_d[c]:.2f})"); ax.set_ylabel("")
axes[0, 0].legend()
savefig("01_top_feature_distributions")
cohen_d.head(10).to_frame("cohen_d")"""),
("md", """Note on the PCA features: the providers fitted the PCA on the *whole* dataset before release, so
the components themselves contain a small amount of information from the future period. We cannot undo
this; it is a known limitation of this benchmark and it slightly favours all models equally."""),
("md", """## 7. Chronological split

Production models score *future* transactions, so the evaluation must be forward in time:
first ~70% of rows (by `Time`) for training, next ~15% for validation (early stopping, model selection,
threshold choice), last ~15% for the one-off test. Rows with an identical timestamp never straddle two
splits. A random split would let the model train on transactions from minutes after the ones it is
tested on."""),
("code", """train, val, test = data.time_split(df)
split_info = data.split_summary({"train": train, "validation": val, "test": test})
display(pd.DataFrame(split_info).T)
fig, ax = plt.subplots(figsize=(11, 1.8))
for (name, s), col in zip(split_info.items(), ["#4c72b0", "#dd8452", "#55a868"]):
    ax.barh(0, s["time_end_h"] - s["time_start_h"], left=s["time_start_h"], color=col)
    ax.text((s["time_start_h"] + s["time_end_h"]) / 2, 0, f"{name}\\n{s['n_rows']:,} rows / {s['n_fraud']} frauds", ha="center", va="center", color="white", fontsize=9)
ax.set_yticks([]); ax.set_xlabel("hours since first transaction"); ax.set_title("Time-ordered split")
savefig("01_split_timeline")"""),
("md", """Observations: the fraud rate drifts down from 0.18% (train) to ~0.12–0.13% (validation/test), and the
validation and test windows (~5–6 h each, on the evening/night of day 2) contain only **55 and 52 frauds**.
Every test metric is therefore estimated from ~52 positives — we report bootstrap confidence intervals
rather than single numbers.

Persist the data-quality facts for `reports/metrics.json`:"""),
("code", """out = {"source": {"name": "ULB credit-card fraud (Dal Pozzolo et al. 2015)", "openml_id": config.OPENML_ID,
                  "url": config.ARFF_URL, "md5": config.ARFF_MD5},
       "validation": checks,
       "deduplication": {"policy": "drop exact duplicate rows, keep first", "rows_removed": int(dup_mask.sum()),
                         "frauds_removed": int(raw.loc[dup_mask, "Class"].sum()), "rows_after": int(len(df)),
                         "frauds_after": int(df.Class.sum())},
       "splits": split_info,
       "eda": {"amount_median_legit": float(amt.loc["legit", "50%"]), "amount_median_fraud": float(amt.loc["fraud", "50%"]),
               "top_effect_sizes": {k: round(float(v), 3) for k, v in cohen_d.head(10).items()}}}
config.REPORTS_DIR.mkdir(exist_ok=True)
(config.REPORTS_DIR / "data_report.json").write_text(json.dumps(out, indent=2))
print("wrote reports/data_report.json")"""),
]

# =========================================================================== 02
NB2 = [
("md", """# 02 · Models, threshold selection and evaluation

Protocol (identical for every model):

| split | used for |
|---|---|
| **train** (first ~70% by time) | fitting; scaler / SMOTE / Isolation Forest fit here only; 5-fold stratified CV for variance |
| **validation** (next ~15%) | XGBoost early stopping, imbalance-variant + hyper-parameter selection, cost-optimal threshold |
| **test** (last ~15%) | touched once, at the end, with thresholds frozen from validation |

**Primary metric: PR-AUC (`average_precision_score`).** With 0.12% positives, accuracy is 99.88% for a
model that never flags anything, and ROC-AUC is dominated by the huge pool of easy negatives (a model can
have ROC-AUC 0.95 while 19 of 20 alerts are false). PR-AUC summarises precision across recall levels,
i.e. *how clean the alert queue is* — what a fraud-operations team actually experiences. Its no-skill
baseline equals the fraud rate (~0.0012 on test), not 0.5.

**Business metric:** each alert costs an analyst review (**€5**); each missed fraud costs its **amount**;
a caught fraud is assumed blocked. The threshold for every model is the one that minimises this cost on
**validation**, then applied unchanged to test."""),
("code", SETUP + """
import joblib, time, xgboost, sklearn, imblearn, shap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression"""),
("code", """df = data.deduplicate(data.load_raw())
train, val, test = data.time_split(df)
X_tr, y_tr = features.xy(train); X_va, y_va = features.xy(val); X_te, y_te = features.xy(test)
amt_va, amt_te = val.Amount.to_numpy(), test.Amount.to_numpy()
hours = {k: (d.Time.max() - d.Time.min()) / 3600 for k, d in [("validation", val), ("test", test)]}
print({k: (len(d), int(d.Class.sum())) for k, d in [("train", train), ("validation", val), ("test", test)]})
print("features:", list(X_tr.columns))
scores_va, scores_te, hyper, cv = {}, {}, {}, {}"""),
("md", "## 1. Baselines\n**Amount rule** — flag the largest transactions (what a team without a model might do).\n**Best single-feature rule** — the single feature with the highest PR-AUC on *train* (sign-adjusted), i.e. a one-line rule such as `V17 < t`.\n**Logistic regression** — standardised features (scaler fit on train inside the pipeline), `class_weight='balanced'`."),
("code", """amount_rule = models.AmountRule().fit(X_tr)
scores_va["rule_amount"], scores_te["rule_amount"] = amount_rule.score(X_va), amount_rule.score(X_te)
hyper["rule_amount"] = {"score": "Amount"}

single = models.SingleFeatureRule().fit(X_tr, y_tr)
scores_va["rule_single_feature"], scores_te["rule_single_feature"] = single.score(X_va), single.score(X_te)
hyper["rule_single_feature"] = {"feature": single.feature_, "sign": single.sign_, "train_pr_auc": single.train_pr_auc_}
print(f"best single feature on train: {'-' if single.sign_ < 0 else ''}{single.feature_} (train PR-AUC {single.train_pr_auc_:.3f})")

lr = models.logistic_regression().fit(X_tr, y_tr)
scores_va["logistic_regression"], scores_te["logistic_regression"] = lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1]
hyper["logistic_regression"] = {"C": 1.0, "class_weight": "balanced", "scaler": "StandardScaler (fit on train)"}
cv["logistic_regression"] = models.cv_pr_auc(lambda a, b, c: models.logistic_regression().fit(a, b).predict_proba(c)[:, 1], X_tr, y_tr)
for k in ["rule_amount", "rule_single_feature", "logistic_regression"]:
    print(f"{k:22s} val PR-AUC {average_precision_score(y_va, scores_va[k]):.4f}")
print("LR 5-fold CV on train:", {k: round(v, 4) for k, v in cv["logistic_regression"].items() if k != "folds"})"""),
("md", """## 2. Unsupervised: Isolation Forest

**Role.** Isolation Forest needs no labels. It covers (a) the **cold-start** case — a new product,
portfolio or market where no chargeback history exists yet — and (b) **novel fraud patterns** that a
supervised model trained on yesterday's fraud has never seen. It scores how *unusual* a transaction is,
which is not the same as how *fraudulent* it is, so we expect it to be much weaker than supervised models
once labels exist.

Two variants, both fit on train only and scored continuously (higher = more anomalous); labels are used
only afterwards, for evaluation:
- `isolation_forest` — fit on **non-fraud** training rows only (novelty-detection setting, possible once some labels exist);
- `isolation_forest_unlabelled` — fit on **all** training rows (true cold start: we cannot remove fraud we don't know about).

No hyper-parameter tuning with labels (that would defeat the cold-start premise): 300 trees, `max_samples=256` (defaults)."""),
("code", """iso = models.isolation_forest().fit(X_tr[y_tr == 0])
scores_va["isolation_forest"], scores_te["isolation_forest"] = models.if_score(iso, X_va), models.if_score(iso, X_te)
iso_all = models.isolation_forest().fit(X_tr)
scores_va["isolation_forest_unlabelled"], scores_te["isolation_forest_unlabelled"] = models.if_score(iso_all, X_va), models.if_score(iso_all, X_te)
for k in ["isolation_forest", "isolation_forest_unlabelled"]:
    hyper[k] = {"n_estimators": 300, "max_samples": 256, "fit_on": "train non-fraud" if k == "isolation_forest" else "all train rows"}
def _if_cv(a, b, c):
    return models.if_score(models.isolation_forest().fit(a[b == 0]), c)
cv["isolation_forest"] = models.cv_pr_auc(_if_cv, X_tr, y_tr)
for k in ["isolation_forest", "isolation_forest_unlabelled"]:
    r = ev.ranking_metrics(y_va, scores_va[k]); print(f"{k:28s} val PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}")"""),
("md", "ROC-AUC ≈ 0.95 next to PR-AUC ≈ 0.03–0.05 is the clearest illustration in this project of why ROC-AUC is misleading under extreme imbalance: the forest ranks most frauds above most legitimate transactions, but the top of its ranking is still dominated by unusual-but-legitimate activity."),
("md", """## 3. Supervised: XGBoost — imbalance handling × hyper-parameter search

Three ways to handle the 1:540 imbalance, each with the **same** 15 randomly sampled hyper-parameter
configurations; every candidate early-stops (patience 100 rounds) on validation PR-AUC:

- `none` — no re-weighting;
- `scale_pos_weight` — positive weight = **neg/pos on train** (≈ 541; the legacy notebook had this inverted at 0.02);
- `smote` — SMOTE on the **training split only** to a 1:10 minority:majority ratio; validation and test stay untouched.

Selection is by validation PR-AUC. Validation is used both for early stopping and selection, so its
score is slightly optimistic; the test set is untouched by all of this."""),
("code", """t0 = time.time()
search = {v: models.search_xgb(v, X_tr, y_tr, X_va, y_va, n_iter=15) for v in ["none", "scale_pos_weight", "smote"]}
print(f"search took {(time.time() - t0) / 60:.1f} min")
variant_table = pd.DataFrame({v: {"best val PR-AUC": r["val_pr_auc"], "median val PR-AUC (15 configs)": np.median([t["val_pr_auc"] for t in r["trials"]]),
                                  "trees": r["params"]["n_estimators_used"]} for v, r in search.items()}).T
display(variant_table)
best_variant = max(search, key=lambda v: search[v]["val_pr_auc"])
print("selected imbalance variant:", best_variant, search[best_variant]["params"])"""),
("code", """fig, ax = plt.subplots(figsize=(7, 3.4))
sns.stripplot(data=pd.DataFrame([{"variant": v, "val PR-AUC": t["val_pr_auc"]} for v, r in search.items() for t in r["trials"]]),
              x="variant", y="val PR-AUC", ax=ax, size=6, alpha=.7)
ax.set_title("XGBoost: validation PR-AUC of 15 configs per imbalance strategy")
savefig("02_xgb_variant_search")
for v, r in search.items():
    scores_va[f"xgb_{v}"] = r["model"].predict_proba(X_va)[:, 1]
    scores_te[f"xgb_{v}"] = r["model"].predict_proba(X_te)[:, 1]
    hyper[f"xgb_{v}"] = r["params"]"""),
("md", "5-fold stratified CV on the train split for every XGBoost variant (selected hyper-parameters, tree count fixed to the early-stopped value, SMOTE re-fit inside each training fold):"),
("code", """def xgb_cv_fn(variant, params):
    p = {k: v for k, v in params.items() if k not in ("n_estimators_used", "scale_pos_weight", "extra_feature")}
    def fn(a, b, c):
        Xf, yf, extra = models.prepare_variant(variant, a, b)
        m = xgboost.XGBClassifier(**{**models.XGB_BASE, "early_stopping_rounds": None, "n_estimators": params["n_estimators_used"], **p, **extra})
        return m.fit(Xf, yf).predict_proba(c)[:, 1]
    return fn
for v, r in search.items():
    cv[f"xgb_{v}"] = models.cv_pr_auc(xgb_cv_fn(v, r["params"]), X_tr, y_tr)
pd.DataFrame({k: {"cv_mean": c["mean"], "cv_std": c["std"]} for k, c in cv.items()}).T"""),
("md", """## 4. Hybrid: Isolation-Forest score as an extra XGBoost feature

Idea: give the supervised model an 'unusualness' signal it might not reconstruct on its own.
To avoid leakage the training-row IF scores are **out-of-fold** (5 folds; each fold's IF is fit on the
other folds' non-fraud rows). Validation/test rows are scored by the IF fit on all non-fraud training rows.
Same imbalance variant and hyper-parameters as the selected XGBoost, so any difference is due to the feature."""),
("code", """X_tr_h = X_tr.assign(if_score=models.oof_if_scores(X_tr, y_tr))
X_va_h = X_va.assign(if_score=scores_va["isolation_forest"])
X_te_h = X_te.assign(if_score=scores_te["isolation_forest"])
bp = {k: v for k, v in search[best_variant]["params"].items() if k != "n_estimators_used"}
Xf, yf, extra = models.prepare_variant(best_variant, X_tr_h, y_tr)
hybrid = models.fit_xgb({**bp, **extra}, Xf, yf, X_va_h, y_va)
scores_va["xgb_hybrid_if"], scores_te["xgb_hybrid_if"] = hybrid.predict_proba(X_va_h)[:, 1], hybrid.predict_proba(X_te_h)[:, 1]
hyper["xgb_hybrid_if"] = {**bp, **extra, "n_estimators_used": int(hybrid.best_iteration) + 1, "extra_feature": "out-of-fold IsolationForest score"}
def hybrid_cv(a, b, c):
    a = a.assign(if_score=models.oof_if_scores(a, b))
    c = c.assign(if_score=models.if_score(models.isolation_forest().fit(a.loc[b == 0, X_tr.columns]), c))
    return xgb_cv_fn(best_variant, hyper["xgb_hybrid_if"])(a, b, c)
cv["xgb_hybrid_if"] = models.cv_pr_auc(hybrid_cv, X_tr, y_tr)
print(f"val PR-AUC  xgb_{best_variant}: {search[best_variant]['val_pr_auc']:.4f}   hybrid: {average_precision_score(y_va, scores_va['xgb_hybrid_if']):.4f}")
print("hybrid CV:", round(cv["xgb_hybrid_if"]["mean"], 4), "+/-", round(cv["xgb_hybrid_if"]["std"], 4))
imp = pd.Series(hybrid.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
print("rank of if_score by gain:", list(imp.index).index("if_score") + 1, "of", len(imp))"""),
("md", "## 5. Thresholds chosen on validation (cost-optimal)\nFor each model: scan every cut-off on validation, keep the one minimising `€5 × alerts + Σ amount of missed frauds`, freeze it."),
("code", """MODEL_ORDER = ["rule_amount", "rule_single_feature", "logistic_regression", "isolation_forest_unlabelled", "isolation_forest",
               "xgb_none", "xgb_scale_pos_weight", "xgb_smote", "xgb_hybrid_if"]
PROBABILISTIC = {"logistic_regression", "xgb_none", "xgb_scale_pos_weight", "xgb_smote", "xgb_hybrid_if"}
thresholds = {}
for k in MODEL_ORDER:
    thr, c = ev.cost_optimal_threshold(y_va, scores_va[k], amt_va)
    thresholds[k] = thr
    print(f"{k:28s} threshold {thr:>12.6g}   val cost EUR {c:>9,.0f}")
val_pr = {k: average_precision_score(y_va, scores_va[k]) for k in MODEL_ORDER}
champion = max([k for k in MODEL_ORDER if k.startswith("xgb_")], key=val_pr.get)
print("\\nchampion (best validation PR-AUC among XGBoost models):", champion)"""),
("code", """# cost curve on validation for the champion
s = scores_va[champion]
grid = np.unique(np.quantile(s, np.linspace(0.95, 1, 400)))
costs = [ev.cost_at_threshold(y_va, s, amt_va, t) for t in grid]
alerts = [(s >= t).sum() for t in grid]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(alerts, costs, color="#4c72b0"); ax.axhline(amt_va[y_va == 1].sum(), ls="--", color="grey", label="no model (all fraud lost)")
ax.axvline((s >= thresholds[champion]).sum(), color="#c44e52", ls=":", label=f"chosen: {(s >= thresholds[champion]).sum()} alerts")
ax.set_xscale("log"); ax.set_xlabel("alerts on validation (log)"); ax.set_ylabel("total cost EUR"); ax.legend()
ax.set_title(f"Validation cost vs number of alerts - {champion}")
savefig("02_cost_curve_validation")"""),
("md", "## 6. Test-set evaluation (one shot, thresholds frozen)"),
("code", """results = {}
for k in MODEL_ORDER:
    results[k] = {"validation": {**ev.ranking_metrics(y_va, scores_va[k]),
                                 "cost": ev.cost_breakdown(y_va, scores_va[k] >= thresholds[k], amt_va)},
                  "test": ev.full_report(y_te, scores_te[k], amt_te, thresholds[k], hours["test"], probabilistic=k in PROBABILISTIC),
                  "cv_train_pr_auc": cv.get(k), "hyperparameters": hyper[k]}
for k in MODEL_ORDER:  # savings relative to baselines
    for b in ["rule_amount", "logistic_regression"]:
        results[k]["test"]["cost"][f"extra_savings_vs_{b}_eur"] = round(results[b]["test"]["cost"]["total_cost_eur"] - results[k]["test"]["cost"]["total_cost_eur"], 2)
rows = []
for k in MODEL_ORDER:
    t = results[k]["test"]; a = t["at_threshold"]
    rows.append({"model": k, "val PR-AUC": results[k]["validation"]["pr_auc"], "test PR-AUC": t["pr_auc"],
                 "95% CI": f"[{t['pr_auc_ci95'][0]:.3f}, {t['pr_auc_ci95'][1]:.3f}]", "test ROC-AUC": t["roc_auc"],
                 "precision": a["precision"], "recall": a["recall"], "F1": a["f1"], "alerts": a["n_alerts"],
                 "TP": a["confusion_matrix"]["tp"], "FP": a["confusion_matrix"]["fp"], "FN": a["confusion_matrix"]["fn"],
                 "net savings EUR": t["cost"]["net_savings_vs_no_model_eur"], "CV PR-AUC (train)": (cv[k]["mean"] if k in cv else np.nan)})
summary = pd.DataFrame(rows).set_index("model")
summary.to_csv(config.REPORTS_DIR / "results_table.csv")
summary"""),
("code", """fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
show = ["rule_single_feature", "logistic_regression", "isolation_forest", "xgb_none", "xgb_scale_pos_weight", "xgb_smote", "xgb_hybrid_if"]
for k in show:
    p, r, _ = precision_recall_curve(y_te, scores_te[k]); axes[0].step(r, p, where="post", label=f"{k} (AP {results[k]['test']['pr_auc']:.3f})", lw=1.4)
    f, t, _ = roc_curve(y_te, scores_te[k]); axes[1].plot(f, t, label=f"{k} ({results[k]['test']['roc_auc']:.3f})", lw=1.4)
axes[0].axhline(y_te.mean(), ls="--", color="grey", lw=1, label=f"no skill ({y_te.mean():.4f})")
axes[0].set_xlabel("recall"); axes[0].set_ylabel("precision"); axes[0].set_title("Precision-recall (test)"); axes[0].legend(fontsize=8)
axes[1].plot([0, 1], [0, 1], ls="--", color="grey", lw=1); axes[1].set_xlabel("false-positive rate"); axes[1].set_ylabel("true-positive rate")
axes[1].set_title("ROC (test)"); axes[1].legend(fontsize=8)
savefig("02_pr_roc_test")"""),
("code", """fig, ax = plt.subplots(figsize=(8, 4))
order = summary.sort_values("test PR-AUC").index
lo = [results[k]["test"]["pr_auc_ci95"][0] for k in order]; hi = [results[k]["test"]["pr_auc_ci95"][1] for k in order]
pt = summary.loc[order, "test PR-AUC"]
ax.errorbar(pt, range(len(order)), xerr=[pt - lo, np.array(hi) - pt], fmt="o", color="#4c72b0", capsize=3)
ax.set_yticks(range(len(order)), order); ax.set_xlabel("test PR-AUC with bootstrap 95% CI (1,000 resamples)")
ax.set_title("Test PR-AUC uncertainty (52 frauds in test)")
savefig("02_test_pr_auc_ci")"""),
("md", "### Did the hybrid help? Paired bootstrap on the test set"),
("code", """paired = {f"xgb_hybrid_if_minus_xgb_{best_variant}": ev.paired_bootstrap_diff(y_te, scores_te["xgb_hybrid_if"], scores_te[f"xgb_{best_variant}"]),
          f"{champion}_minus_logistic_regression": ev.paired_bootstrap_diff(y_te, scores_te[champion], scores_te["logistic_regression"]),
          "xgb_scale_pos_weight_minus_xgb_none": ev.paired_bootstrap_diff(y_te, scores_te["xgb_scale_pos_weight"], scores_te["xgb_none"]),
          "xgb_smote_minus_xgb_none": ev.paired_bootstrap_diff(y_te, scores_te["xgb_smote"], scores_te["xgb_none"])}
pd.DataFrame(paired).T"""),
("md", "### Alert budget: precision@k and alerts per day\nThe test window is ~6 hours. If the review team can handle *N* alerts/day, the relevant operating point is the top *k = N × window/24* scores."),
("code", """ks = [25, 50, 100, 200, 500]
for k in results:
    results[k]["test"]["precision_at_k"] = ev.precision_at_k(y_te, scores_te[k], ks)
pk = pd.DataFrame({k: {f"P@{kk}": results[k]["test"]["precision_at_k"][kk]["precision"] for kk in ks}
                   for k in ["rule_single_feature", "logistic_regression", "isolation_forest", champion]}).T
budget = {}
for per_day in [100, 250, 500, 1000]:
    kk = int(round(per_day * hours["test"] / 24))
    pr = ev.precision_at_k(y_te, scores_te[champion], [kk])[kk]
    budget[per_day] = {"k_in_test_window": kk, **pr}
display(pk)
pd.DataFrame(budget).T.rename_axis("alerts/day budget")"""),
("md", """### Calibration

Re-weighting and SMOTE deliberately distort predicted probabilities (they inflate the fraud
probability), so a `scale_pos_weight` model's score is a *ranking*, not a probability. If downstream
decisions use the probability (expected-loss = p × amount), it must be re-calibrated.
Here we fit an **isotonic** map on validation and check it on test."""),
("code", """fig, ax = plt.subplots(figsize=(6, 5))
brier = {}
for k in ["logistic_regression", "xgb_none", "xgb_scale_pos_weight", "xgb_smote"]:
    ft, mp = calibration_curve(y_te, scores_te[k], n_bins=10, strategy="quantile")
    ax.plot(mp, ft, marker="o", ms=3, label=f"{k} (Brier {results[k]['test']['brier']:.5f})")
    brier[k] = results[k]["test"]["brier"]
iso_cal = IsotonicRegression(out_of_bounds="clip").fit(scores_va[champion], y_va)
p_cal_te = iso_cal.predict(scores_te[champion])
ft, mp = calibration_curve(y_te, p_cal_te, n_bins=10, strategy="quantile")
brier[f"{champion}_isotonic"] = float(ev.brier_score_loss(y_te, p_cal_te))
ax.plot(mp, ft, marker="s", ms=3, color="black", label=f"{champion} + isotonic (Brier {brier[f'{champion}_isotonic']:.5f})")
ax.plot([0, 1], [0, 1], ls="--", color="grey"); ax.set_xscale("symlog", linthresh=1e-3); ax.set_yscale("symlog", linthresh=1e-3)
ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed fraud rate"); ax.legend(fontsize=7); ax.set_title("Calibration on test (quantile bins)")
savefig("02_calibration_test")
pd.Series(brier, name="test Brier")"""),
("md", """### Amount-aware decision rule

The cost-optimal *global* threshold treats a €1 and a €1,000 transaction the same. With calibrated
probabilities the Bayes-optimal rule is example-dependent: **review if p(fraud) × amount > €5**.
(Probability calibrated on validation with isotonic regression; no threshold to tune.)"""),
("code", """flag_ev = p_cal_te * amt_te > config.REVIEW_COST
amount_aware = {"rule": "isotonic-calibrated p(fraud) * Amount > review cost", "model": champion,
                **ev.threshold_metrics(y_te, flag_ev.astype(float), 0.5), "cost": ev.cost_breakdown(y_te, flag_ev, amt_te)}
amount_aware.pop("threshold")
pd.DataFrame({"global threshold": {"alerts": results[champion]["test"]["at_threshold"]["n_alerts"], "recall": results[champion]["test"]["at_threshold"]["recall"],
                                   "precision": results[champion]["test"]["at_threshold"]["precision"], "net savings EUR": results[champion]["test"]["cost"]["net_savings_vs_no_model_eur"]},
              "p x amount > 5": {"alerts": amount_aware["n_alerts"], "recall": amount_aware["recall"], "precision": amount_aware["precision"],
                                 "net savings EUR": amount_aware["cost"]["net_savings_vs_no_model_eur"]}}).T"""),
("code", """from sklearn.metrics import ConfusionMatrixDisplay
cm = results[champion]["test"]["at_threshold"]["confusion_matrix"]
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ConfusionMatrixDisplay(np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]), display_labels=["legit", "fraud"]).plot(ax=ax, colorbar=False, values_format=",")
ax.set_title(f"{champion} on test\\n(threshold from validation)")
savefig("02_confusion_matrix_champion")"""),
("md", """## Findings (seed 42; numbers also in `reports/metrics.json`)

- **Supervised models win clearly.** XGBoost reaches test PR-AUC ≈ 0.75 (95% CI ≈ 0.64–0.86) vs 0.69 for
  logistic regression, 0.52 for the best single-feature rule (−V17) and 0.04–0.05 for Isolation Forest.
  The XGBoost − LR gap (+0.06) is suggestive but its paired-bootstrap CI touches 0: with 52 test frauds,
  differences of a few points are not resolvable.
- **The "flag big amounts" rule is worse than random** (ROC-AUC 0.42): frauds here are typically small.
- **Imbalance handling did not matter for ranking.** No re-weighting, `scale_pos_weight=neg/pos` and SMOTE
  are within ±0.01 PR-AUC of each other on validation and test (all paired CIs include 0); 5-fold CV on
  train slightly prefers `scale_pos_weight`. Selection by validation picked `none`. What re-weighting and
  SMOTE *do* change is calibration (Brier 0.0004 → 0.0007 → 0.0022): they inflate probabilities, so a
  re-weighted score must not be read as a probability without re-calibration.
- **Hybrid (IF score as a feature):** −0.006 PR-AUC on validation, +0.008 on test, paired 95% CI
  [−0.003, +0.024]. **No reliable improvement**; the supervised model already captures what the
  anomaly score adds. It is not adopted.
- **Business view (test window ≈ 6 h):** at the validation-chosen threshold the champion raises 48 alerts
  (≈ 190/day), catches 39 of 52 frauds (precision 0.81, recall 0.75) and saves ≈ €3,556 of €6,169 fraud
  exposure (58%) after €240 review cost — ≈ €300 more than logistic regression and ≈ €2,960 more than the amount rule.
  The 13 missed frauds carry €2,372, so recall on high-value fraud is the main lever left.
- **Amount-aware rule** (calibrated p × amount > €5) gives similar savings with lower recall: it skips small
  frauds whose expected loss is below the review cost — the economically intended behaviour.
- **Isolation Forest** is a poor fraud detector here (precision ≈ 6% at its cost-optimal threshold), which
  is expected: it finds *unusual* transactions, and most unusual transactions are legitimate. Its role is
  cold start and a novelty queue, not replacing the supervised model.
- Validation (55 frauds) was used for early stopping, 45 hyper-parameter trials and thresholds, so the
  validation scores are optimistic — the drop from validation (0.87) to test (0.75) is consistent with that
  and with the declining fraud rate over time."""),
("md", "## 7. Save model bundle and `reports/metrics.json`"),
("code", """config.MODELS_DIR.mkdir(exist_ok=True)
champ_model = hybrid if champion == "xgb_hybrid_if" else search[champion.replace("xgb_", "")]["model"]
joblib.dump({"model": champ_model, "name": champion, "uses_if_feature": champion == "xgb_hybrid_if", "iso_forest": iso,
             "threshold": thresholds[champion], "features": list(X_tr_h.columns if champion == "xgb_hybrid_if" else X_tr.columns),
             "calibrator": iso_cal}, config.MODELS_DIR / "champion.joblib")
data_report = json.loads((config.REPORTS_DIR / "data_report.json").read_text())
metrics = {
    "generated_by": "notebooks/02_modeling_evaluation.ipynb",
    "seed": config.SEED,
    "library_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                         "xgboost": xgboost.__version__, "imbalanced-learn": imblearn.__version__, "shap": shap.__version__},
    "data": data_report,
    "features": list(X_tr.columns),
    "evaluation_protocol": {"primary_metric": "PR-AUC = sklearn average_precision_score", "threshold_selection": "cost-optimal on validation, frozen for test",
                            "cost_model": {"review_cost_per_alert_eur": config.REVIEW_COST, "missed_fraud_cost": "transaction amount", "caught_fraud_cost": "0 (blocked)"},
                            "bootstrap_resamples": config.N_BOOTSTRAP, "cv": "stratified 5-fold on train split only", "test_window_hours": hours["test"]},
    "xgb_imbalance_variant_selection": {v: {"best_val_pr_auc": r["val_pr_auc"], "params": r["params"], "trials": r["trials"]} for v, r in search.items()},
    "selected_xgb_variant": best_variant,
    "champion": champion,
    "models": results,
    "paired_bootstrap_test_pr_auc": paired,
    "alert_budget_champion_test": {str(k): v for k, v in budget.items()},
    "calibration_test_brier": brier,
    "amount_aware_rule_champion_test": amount_aware,
}
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, float) and not np.isfinite(o): return None
    return o
config.METRICS_PATH.write_text(json.dumps(_clean(metrics), indent=2))
np.savez_compressed(config.MODELS_DIR / "test_scores.npz", **{k: v for k, v in scores_te.items()})
print("wrote", config.METRICS_PATH)"""),
]

# =========================================================================== 03
NB3 = [
("md", """# 03 · Explainability, monitoring and production notes

Loads the champion model saved by notebook 02, explains it with SHAP (global + local), and quantifies
drift between training and test periods with the Population Stability Index."""),
("code", SETUP + """
import joblib, shap"""),
("code", """bundle = joblib.load(config.MODELS_DIR / "champion.joblib")
model, name, thr = bundle["model"], bundle["name"], bundle["threshold"]
df = data.deduplicate(data.load_raw())
train, val, test = data.time_split(df)
X_tr, y_tr = features.xy(train); X_te, y_te = features.xy(test)
if bundle["uses_if_feature"]:
    X_te = X_te.assign(if_score=models.if_score(bundle["iso_forest"], X_te))
    X_tr = X_tr.assign(if_score=models.if_score(bundle["iso_forest"], X_tr))
p_te = model.predict_proba(X_te[bundle["features"]])[:, 1]
flagged = test.assign(score=p_te, flagged=p_te >= thr)
print(f"champion: {name}; threshold {thr:.4g}; test alerts {flagged.flagged.sum()} (TP {(flagged.flagged & (flagged.Class == 1)).sum()})")"""),
("md", "## 1. Global explanation (SHAP, TreeExplainer)\nComputed on all test frauds plus a random sample of 5,000 legitimate test transactions. Values are in log-odds space."),
("code", """rng = np.random.default_rng(config.SEED)
idx = np.r_[np.flatnonzero(y_te == 1), rng.choice(np.flatnonzero(y_te == 0), 5000, replace=False)]
Xs = X_te.iloc[idx][bundle["features"]]
explainer = shap.TreeExplainer(model)
sv = explainer(Xs)
plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False); plt.title(f"SHAP summary - {name} (test sample)"); savefig("03_shap_summary_beeswarm")
plt.figure(); shap.plots.bar(sv, max_display=15, show=False); plt.title("Mean |SHAP| (global importance)"); savefig("03_shap_global_bar")
global_imp = pd.Series(np.abs(sv.values).mean(0), index=Xs.columns).sort_values(ascending=False)
global_imp.head(10).to_frame("mean |SHAP|")"""),
("md", "## 2. Local explanations of flagged transactions\nTwo correctly flagged frauds (highest score, and the largest amount among caught frauds) and the highest-scoring false positive."),
("code", """tp = flagged[flagged.flagged & (flagged.Class == 1)]
fp = flagged[flagged.flagged & (flagged.Class == 0)]
picks = {"TP_highest_score": tp.score.idxmax(), "TP_largest_amount": tp.Amount.idxmax()}
if len(fp): picks["FP_highest_score"] = fp.score.idxmax()
local = {}
for label, i in picks.items():
    e = explainer(X_te.loc[[i], bundle["features"]])
    plt.figure(); shap.plots.waterfall(e[0], max_display=10, show=False)
    plt.title(f"{label}: Amount EUR {test.Amount[i]:.2f}, p={p_te[i]:.3f}, label={int(test.Class[i])}"); savefig(f"03_shap_local_{label}")
    contrib = pd.Series(e.values[0], index=bundle["features"]).sort_values(key=abs, ascending=False)
    local[label] = {"row_in_test": int(i), "amount_eur": float(test.Amount[i]), "score": float(p_te[i]), "label": int(test.Class[i]),
                    "top_contributions_logodds": {k: round(float(v), 3) for k, v in contrib.head(5).items()}}
pd.DataFrame({k: v["top_contributions_logodds"] for k, v in local.items()})"""),
("md", """**Interpretability limitation.** `V1`–`V28` are anonymous PCA components, so "V14 pushed the score up"
is not a reason a fraud analyst, a customer or a regulator can act on. In production the model would be
trained on raw, named features (merchant category, country mismatch, time since last transaction,
velocity counts, amount vs customer's typical amount, device / channel, ...) and SHAP values would be
mapped to a small catalogue of **reason codes** (e.g. *"amount 8× customer's 90-day median"*,
*"first transaction at this merchant country"*). Top-3 reason codes accompany each alert in the
analyst's case-management UI and support adverse-action / customer explanations."""),
("md", "## 3. Drift: PSI train → test\nPSI of every feature and of the model score, with quantile bins from the training period (<0.1 stable, 0.1–0.25 moderate, >0.25 significant)."),
("code", """p_tr = model.predict_proba(X_tr[bundle["features"]])[:, 1]
psi = pd.Series({c: ev.psi(X_tr[c], X_te[c]) for c in bundle["features"]}).sort_values(ascending=False)
psi_score = ev.psi(p_tr, p_te)
fig, ax = plt.subplots(figsize=(11, 3.6))
psi.plot.bar(ax=ax, color=np.where(psi > .25, "#c44e52", np.where(psi > .1, "#dd8452", "#4c72b0")))
ax.axhline(.1, ls="--", color="grey", lw=1); ax.axhline(.25, ls="--", color="#c44e52", lw=1)
ax.set_ylabel("PSI (train -> test)"); ax.set_title(f"Feature drift; model-score PSI = {psi_score:.3f}")
savefig("03_psi_drift")
print(f"score PSI: {psi_score:.3f};  fraud rate train {y_tr.mean():.4%} -> test {y_te.mean():.4%}")
psi.head(8).to_frame("PSI")"""),
("md", "The hour-of-day features drift the most (PSI > 5), followed by V1, V3 and V28, which evidently encode time-of-day behaviour too. Yet the **model-score PSI is only ≈ 0.006**: the model relies on V4/V12/V14/V10, which are stable. Feature-level PSI alarms without score drift are a reason to investigate, not automatically to retrain.\n\nThe hour-of-day drift itself: the test window is evening/night only, while training covers full days. This is an artefact of a two-day dataset (a real production comparison would use the same weekday/hour window, or a rolling baseline), and a good example of why PSI alerts need context before triggering a retrain."),
("code", """m = json.loads(config.METRICS_PATH.read_text())
m["explainability"] = {"method": "shap.TreeExplainer on test frauds + 5,000 sampled legit test rows",
                       "global_mean_abs_shap_top10": {k: round(float(v), 4) for k, v in global_imp.head(10).items()}, "local_examples": local}
m["monitoring"] = {"psi_score_train_to_test": round(psi_score, 4), "psi_features_train_to_test": {k: round(float(v), 4) for k, v in psi.items()},
                   "fraud_rate_train": float(y_tr.mean()), "fraud_rate_test": float(y_te.mean())}
config.METRICS_PATH.write_text(json.dumps(m, indent=2))
print("updated", config.METRICS_PATH)"""),
("md", """## 4. Production notes

**Scoring mode.** Card authorisation needs a decision in the authorisation path, so fraud scoring is
**real-time** (synchronous, per transaction): typical budget is tens of milliseconds end to end, of which
model inference should take < 5 ms. A ~1,000-tree XGBoost on ~30 features scores in well under 1 ms on a
CPU (or can be compiled, e.g. with Treelite/ONNX). The expensive part is **features**: velocity and
customer-profile aggregates must come from a low-latency online feature store, computed with the same
code as the offline training features to avoid training/serving skew. **Batch** scoring is still used for
back-testing, champion/challenger comparison, retrospective review of the day's transactions, and
the Isolation-Forest "novelty" queue, which does not need to block authorisations.

**Decisioning.** Model score → policy layer (thresholds per segment, hard rules, allow/deny lists) →
*approve / step-up authentication (3-D Secure, SMS) / decline / queue for review*. The threshold is a
business parameter driven by analyst capacity (alerts/day) and cost, not a modelling constant; it is
re-set when costs, capacity or the fraud rate move.

**Monitoring.**
- *Input drift:* PSI per feature and on the score distribution (daily, same weekday/hour baseline); alert at PSI > 0.25.
- *Output:* alert volume, alert rate per segment, share of step-ups/declines; sudden changes are often upstream data bugs.
- *Outcome:* precision of reviewed alerts (fast, analyst-labelled), and recall / PR-AUC once labels mature.
- *Label delay:* fraud labels mostly arrive via **chargebacks**, weeks to ~90+ days later. Performance on recent data is therefore unknown at first: track early proxies (analyst confirmations, customer disputes), and compute "matured" metrics on cohorts older than the chargeback window.
- *Data quality:* schema/null/range checks like `src/data.validate` in the pipeline, plus duplicate detection.

**Retraining.** Scheduled (e.g. monthly) on a rolling window whose labels have matured, plus triggered
retraining on sustained drift or a drop in reviewed-alert precision. Every candidate is validated
forward in time and deployed as a **challenger** (shadow mode, then a small traffic share) before
replacing the champion. Model, data snapshot and threshold are versioned together.

**Feedback loop and selection bias.** Analysts only review what the model flags and declined
transactions never become chargebacks, so labels are biased towards what the current model already
catches. Mitigations: keep a small random sample of unflagged transactions for review (exploration),
record decisions and outcomes, and keep the unsupervised score in the loop to surface new patterns that
the supervised model has no labels for.

**Fairness and GDPR.**
- Do not use protected attributes (or obvious proxies) as features; test alert rates and false-positive
  rates across customer segments (age band, nationality, region) — false positives are customer harm
  (declined cards, friction).
- GDPR: fraud prevention is a legitimate interest (Recital 47), but data minimisation, purpose limitation,
  retention limits and pseudonymisation still apply. Art. 22 restricts *solely automated* decisions with
  significant effects; human review for declines/blocks and the ability to explain a decision (reason
  codes) are required. A DPIA is expected for large-scale profiling. Under the EU AI Act, fraud detection
  is explicitly carved out of the "high-risk" credit-scoring category, but documentation, monitoring and
  human oversight remain good practice (and model-risk governance, e.g. EBA guidelines, applies in banks).
"""),
]


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)


if __name__ == "__main__":
    write("01_eda_data_validation.ipynb", NB1)
    write("02_modeling_evaluation.ipynb", NB2)
    write("03_explainability_production.ipynb", NB3)
    print("notebooks written")
