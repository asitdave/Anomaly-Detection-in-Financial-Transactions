"""Loading, validation, de-duplication and the chronological split."""
import numpy as np
import pandas as pd

from src import config


def load_raw():
    if not config.RAW_PARQUET.exists():
        raise FileNotFoundError("Run `python -m src.download_data` first.")
    return pd.read_parquet(config.RAW_PARQUET)


def validate(df):
    """Schema / dtype / null / range / duplicate checks. Raises on hard failures,
    returns a dict of facts for reporting."""
    assert list(df.columns) == config.RAW_COLS, "schema mismatch"
    feat = df.drop(columns=config.TARGET)
    assert all(np.issubdtype(t, np.floating) for t in feat.dtypes), "non-float feature"
    assert set(df[config.TARGET].unique()) <= {0, 1}, "target not binary"
    n_null = int(df.isna().sum().sum())
    assert n_null == 0, f"{n_null} nulls"
    assert np.isfinite(feat.to_numpy()).all(), "inf values"
    assert (df["Amount"] >= 0).all(), "negative amounts"
    assert (df["Time"] >= 0).all() and df["Time"].is_monotonic_increasing, "Time not sorted/non-negative"

    dup_mask = df.duplicated(keep="first")
    # duplicates that differ only in the label would be label noise
    feat_dups_all = feat.duplicated(keep=False)
    conflicting = int(df[feat_dups_all].groupby(list(feat.columns))[config.TARGET].nunique().gt(1).sum())
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_nulls": n_null,
        "n_fraud": int(df[config.TARGET].sum()),
        "fraud_rate": float(df[config.TARGET].mean()),
        "n_exact_duplicate_rows": int(dup_mask.sum()),
        "n_fraud_among_duplicates": int(df.loc[dup_mask, config.TARGET].sum()),
        "n_label_conflicting_duplicate_groups": conflicting,
        "n_zero_amount": int((df["Amount"] == 0).sum()),
        "time_span_hours": float(df["Time"].max() / 3600),
    }


def deduplicate(df):
    """Drop exact duplicate rows (all 31 columns identical), keeping the first.

    Rationale: identical Time + 28 PCA values + Amount are almost certainly
    double-logged records, not independent events. Keeping them would let the
    same row sit in both the train and validation folds of random CV
    (optimistic leakage) and over-weight those transactions."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def time_split(df, train_frac=config.TRAIN_FRAC, val_frac=config.VAL_FRAC):
    """Chronological split on `Time`. Cut points are the row quantiles of Time,
    and rows are assigned by Time (so transactions with the same timestamp
    never straddle two splits)."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    t1 = df["Time"].iloc[int(len(df) * train_frac)]
    t2 = df["Time"].iloc[int(len(df) * (train_frac + val_frac))]
    train = df[df["Time"] < t1].reset_index(drop=True)
    val = df[(df["Time"] >= t1) & (df["Time"] < t2)].reset_index(drop=True)
    test = df[df["Time"] >= t2].reset_index(drop=True)
    return train, val, test


def forward_windows(df, first_test_hour=18, hours=6):
    """Yield (start_hour, train, val, test) for consecutive test windows.

    Validation is the window just before the test window and train is everything
    earlier, so each window only ever uses its own past."""
    hour = df["Time"] / 3600
    for start in range(first_test_hour, 48, hours):
        yield (
            start,
            df[hour < start - hours],
            df[(hour >= start - hours) & (hour < start)],
            df[(hour >= start) & (hour < start + hours)],
        )


def split_summary(splits):
    out = {}
    for name, d in splits.items():
        hours = (d["Time"].max() - d["Time"].min()) / 3600
        out[name] = {
            "n_rows": int(len(d)),
            "n_fraud": int(d[config.TARGET].sum()),
            "fraud_rate": float(d[config.TARGET].mean()),
            "time_start_h": round(float(d["Time"].min() / 3600), 3),
            "time_end_h": round(float(d["Time"].max() / 3600), 3),
            "duration_hours": round(float(hours), 3),
            "fraud_amount_eur": round(float(d.loc[d[config.TARGET] == 1, "Amount"].sum()), 2),
        }
    return out
