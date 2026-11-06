"""Feature engineering. Everything here is row-wise (stateless) except the
scaler inside the logistic-regression pipeline, which is fit on train only."""
import numpy as np
import pandas as pd

from src import config


def build_features(df):
    """V1..V28 as provided, log-amount, and hour-of-day encoded cyclically.

    Raw `Time` (seconds since the first transaction) is NOT used as a feature:
    it is monotone in the split variable, so a model would learn
    "later = different" and extrapolate badly to the test period."""
    X = df[config.PCA_COLS].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    hour = (df["Time"] % 86_400) / 3_600
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return X


def xy(df):
    return build_features(df), df[config.TARGET].to_numpy()


FEATURES = [*config.PCA_COLS, "log_amount", "hour_sin", "hour_cos"]
