"""Metrics: ranking quality, thresholded metrics, business cost, bootstrap CIs,
calibration and drift (PSI)."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


# ---------------------------------------------------------------- cost model
def cost_at_threshold(y, score, amount, thr, review_cost=config.REVIEW_COST):
    """Total cost = review cost for every alert + amount of every missed fraud."""
    flag = score >= thr
    fn_loss = amount[(y == 1) & ~flag].sum()
    return review_cost * flag.sum() + fn_loss


def cost_breakdown(y, flag, amount, review_cost=config.REVIEW_COST):
    y, flag, amount = np.asarray(y), np.asarray(flag, bool), np.asarray(amount)
    fraud_total = float(amount[y == 1].sum())
    caught = float(amount[(y == 1) & flag].sum())
    missed = fraud_total - caught
    review = float(review_cost * flag.sum())
    total = review + missed
    return {
        "fraud_amount_total_eur": round(fraud_total, 2),
        "fraud_amount_caught_eur": round(caught, 2),
        "fraud_amount_missed_eur": round(missed, 2),
        "review_cost_eur": round(review, 2),
        "total_cost_eur": round(total, 2),
        "cost_no_model_eur": round(fraud_total, 2),  # nothing reviewed, all fraud lost
        "net_savings_vs_no_model_eur": round(fraud_total - total, 2),
        "pct_fraud_amount_saved": round(100 * (fraud_total - total) / fraud_total, 2) if fraud_total else None,
    }


def cost_optimal_threshold(y, score, amount, review_cost=config.REVIEW_COST):
    """Scan every distinct score as a cut-off and return the one with minimal
    total cost. Vectorised: sort by score descending, accumulate."""
    y, score, amount = np.asarray(y), np.asarray(score), np.asarray(amount)
    order = np.argsort(-score, kind="stable")
    s, yy, aa = score[order], y[order], amount[order]
    caught = np.cumsum(aa * yy)  # fraud amount caught when flagging top-i
    n_flag = np.arange(1, len(s) + 1)
    cost = review_cost * n_flag + (aa[yy == 1].sum() - caught)
    # only cut where the score changes (ties flagged together)
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    cost = np.where(last_of_tie, cost, np.inf)
    no_flag_cost = aa[yy == 1].sum()
    i = int(np.argmin(cost))
    if cost[i] >= no_flag_cost:
        return float(np.inf), float(no_flag_cost)
    return float(s[i]), float(cost[i])


# ---------------------------------------------------------- headline metrics
def threshold_metrics(y, score, thr):
    flag = score >= thr
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "n_alerts": int(flag.sum()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def precision_at_k(y, score, ks):
    order = np.argsort(-score, kind="stable")
    y_sorted = np.asarray(y)[order]
    n_pos = y_sorted.sum()
    return {
        int(k): {"precision": float(y_sorted[:k].mean()), "recall": float(y_sorted[:k].sum() / n_pos)}
        for k in ks
    }


def bootstrap_ci(y, score, metric=average_precision_score, n=config.N_BOOTSTRAP, seed=config.SEED, alpha=0.05):
    """Percentile bootstrap over rows (resampling the test set)."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        stats.append(metric(y[idx], score[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, score_a, score_b, metric=average_precision_score, n=config.N_BOOTSTRAP, seed=config.SEED):
    """CI of metric(a) - metric(b) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, score_a, score_b))
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        d.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
    d = np.asarray(d)
    return {
        "delta": float(metric(y, a) - metric(y, b)),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "p_delta_le_0": float((d <= 0).mean()),
    }


def ranking_metrics(y, score, with_ci=False):
    out = {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
    }
    if with_ci:
        out["pr_auc_ci95"] = list(bootstrap_ci(y, score))
    return out


def full_report(y, score, amount, thr, duration_hours, ks=(50, 100, 200, 500), probabilistic=False):
    """Everything we report for one model on one split, at a fixed threshold.
    Brier score only for models whose output is meant as a probability."""
    rep = ranking_metrics(y, score, with_ci=True)
    if probabilistic:
        rep["brier"] = float(brier_score_loss(y, score))
    rep["at_threshold"] = threshold_metrics(y, score, thr)
    rep["at_threshold"]["alerts_per_day"] = round(rep["at_threshold"]["n_alerts"] / (duration_hours / 24), 1)
    rep["cost"] = cost_breakdown(y, score >= thr, amount)
    rep["precision_at_k"] = precision_at_k(y, score, ks)
    return rep


# --------------------------------------------------------------------- drift
def psi(expected, actual, bins=10, eps=1e-6):
    """Population Stability Index with quantile bins from the reference
    (`expected`) distribution. Rule of thumb: <0.1 stable, 0.1-0.25 moderate,
    >0.25 significant shift."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
