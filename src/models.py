"""Model definitions and training routines.

All fitting uses the training split only; the validation split is used for
early stopping, model/variant selection and threshold choice; the test split
is touched once, for final reporting."""
import time

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config


# ------------------------------------------------------------------ baselines
class AmountRule:
    """'Flag large transactions' - the rule a fraud team without a model might use.
    Score = Amount; the cut-off is chosen later like for any other score."""

    def fit(self, X, y=None):
        return self

    def score(self, X):
        return np.expm1(X["log_amount"].to_numpy())


class SingleFeatureRule:
    """Best single feature on TRAIN (by PR-AUC, sign-adjusted) used as a score.
    A one-line rule like `V14 < -t`: shows how much a single feature carries."""

    def fit(self, X, y):
        best = (-1, None, 1)
        for c in X.columns:
            for sign in (1, -1):
                ap = average_precision_score(y, sign * X[c].to_numpy())
                if ap > best[0]:
                    best = (ap, c, sign)
        self.train_pr_auc_, self.feature_, self.sign_ = best
        return self

    def score(self, X):
        return self.sign_ * X[self.feature_].to_numpy()


def logistic_regression():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, random_state=config.SEED),
    )


# --------------------------------------------------------------- unsupervised
def isolation_forest(n_estimators=300, max_samples=256):
    # contamination only sets predict()'s cut-off; we use the continuous score
    return IsolationForest(
        n_estimators=n_estimators, max_samples=max_samples, random_state=config.SEED, n_jobs=-1
    )


def if_score(model, X):
    """Higher = more anomalous (sklearn's score_samples is the opposite)."""
    return -model.score_samples(X)


def oof_if_scores(X, y, n_splits=5, normal_only=True):
    """Out-of-fold Isolation-Forest scores for the training rows, so that the
    hybrid XGBoost never sees an IF score computed on a row the IF was fit on."""
    oof = np.zeros(len(X))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    for tr, ho in skf.split(X, y):
        fit_idx = tr[y[tr] == 0] if normal_only else tr
        m = isolation_forest().fit(X.iloc[fit_idx])
        oof[ho] = if_score(m, X.iloc[ho])
    return oof


# ------------------------------------------------------------------- XGBoost
XGB_BASE = dict(
    n_estimators=2000,
    early_stopping_rounds=100,
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=8,
    random_state=config.SEED,
)

XGB_SPACE = {
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.02, 0.05, 0.1],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9],
    "reg_lambda": [1, 5, 10],
    "gamma": [0, 1],
}


def neg_pos_ratio(y):
    return float((y == 0).sum() / (y == 1).sum())


def prepare_variant(variant, X, y):
    """Returns (X_fit, y_fit, extra_params) for an imbalance-handling variant.
    SMOTE is applied to the training split ONLY - never to validation/test."""
    if variant == "none":
        return X, y, {}
    if variant == "scale_pos_weight":
        return X, y, {"scale_pos_weight": neg_pos_ratio(y)}
    if variant == "smote":
        # sampling_strategy=0.1 -> minority becomes 10% of majority (not 50/50:
        # full balancing on ~200k rows mostly adds interpolated noise)
        Xs, ys = SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=config.SEED).fit_resample(X, y)
        return Xs, ys, {}
    raise ValueError(variant)


def fit_xgb(params, X, y, X_val, y_val):
    m = XGBClassifier(**{**XGB_BASE, **params})
    m.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
    return m


def search_xgb(variant, X, y, X_val, y_val, n_iter=15, seed=config.SEED, log=print):
    """Random search over XGB_SPACE; each candidate early-stops on validation
    PR-AUC. Returns the best model and the full trial log. The same sampled
    configurations are used for every variant (same seed) for a fair comparison."""
    X_fit, y_fit, extra = prepare_variant(variant, X, y)
    trials, best = [], None
    for i, p in enumerate(ParameterSampler(XGB_SPACE, n_iter=n_iter, random_state=seed)):
        t0 = time.time()
        m = fit_xgb({**p, **extra}, X_fit, y_fit, X_val, y_val)
        ap = average_precision_score(y_val, m.predict_proba(X_val)[:, 1])
        trials.append({**p, "best_iteration": int(m.best_iteration), "val_pr_auc": float(ap)})
        log(f"[{variant}] {i + 1}/{n_iter} val PR-AUC={ap:.4f} iters={m.best_iteration} ({time.time() - t0:.0f}s)")
        if best is None or ap > best[0]:
            best = (ap, m, {**p, **extra, "n_estimators_used": int(m.best_iteration) + 1})
    return {"variant": variant, "val_pr_auc": float(best[0]), "model": best[1], "params": best[2], "trials": trials}


# ------------------------------------------------------- cross-validation
def cv_pr_auc(make_and_score, X, y, n_splits=5):
    """Stratified K-fold on the TRAIN split only (variance estimate).
    `make_and_score(X_tr, y_tr, X_ho) -> scores`. Note: random folds on
    temporal data mix past and future, so these numbers are expected to be
    more optimistic than the forward-in-time validation/test numbers."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    scores = []
    for tr, ho in skf.split(X, y):
        s = make_and_score(X.iloc[tr], y[tr], X.iloc[ho])
        scores.append(float(average_precision_score(y[ho], s)))
    return {"folds": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1))}
