"""
train_model.py
---------------
Trains and saves the fixed model for the NYC Taxi Trip Duration project.

Usage:
    python train_model.py --train split/train.csv --val split/val.csv
    python train_model.py --train split_sample/train.csv --val split_sample/val.csv

Outputs:
    model.joblib   - a dict bundle containing the fitted pipeline, the fitted
                      pickup/dropoff KMeans models, the feature list, and the
                      column dtypes needed to reproduce this exact pipeline
                      at inference time (see predict.py).
"""

import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    filter_training_outliers,
)

RANDOM_STATE = 42
N_CLUSTERS = 25
RIDGE_ALPHA = 1.0  # fixed per project spec


def load_raw(path):
    df = pd.read_csv(path)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["log_trip_duration"] = np.log1p(df["trip_duration"])
    return df


def build_pipeline():
    """The fixed model: OHE + scaling into Ridge(alpha=1). Never tuned."""
    column_transformer = ColumnTransformer(
        [
            ("ohe", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("scaling", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[
        ("preprocess", column_transformer),
        ("regression", Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)),
    ])


def evaluate(model, df, name):
    """Report metrics in both log-space (what the model is fit on) and
    seconds-space (real-world units). See EDA notebook / PDF for why both
    are reported: log-space R2 is the fair comparison point across splits,
    since seconds-space RMSE/R2 are extremely sensitive to a handful of
    long-tail trips and can swing a lot between splits even when the
    underlying fit barely changes.
    """
    y_true_log = df["log_trip_duration"].values
    y_pred_log = model.predict(df[ALL_FEATURES])

    rmse_log = root_mean_squared_error(y_true_log, y_pred_log)
    r2_log = r2_score(y_true_log, y_pred_log)

    y_true_s = df["trip_duration"].values
    y_pred_s = np.expm1(y_pred_log)
    rmse_s = root_mean_squared_error(y_true_s, y_pred_s)
    mae_s = mean_absolute_error(y_true_s, y_pred_s)
    r2_s = r2_score(y_true_s, y_pred_s)

    print(f"[{name:>5}] log-space   RMSE={rmse_log:.4f}  R2={r2_log:.4f}")
    print(f"[{name:>5}] seconds     RMSE={rmse_s:8.2f}  MAE={mae_s:7.2f}  R2={r2_s:.4f}")
    return {
        "rmse_log": rmse_log, "r2_log": r2_log,
        "rmse_s": rmse_s, "mae_s": mae_s, "r2_s": r2_s,
    }


def main():
    parser = argparse.ArgumentParser(description="Train the fixed Ridge model for NYC taxi trip duration.")
    parser.add_argument("--train", default="split_sample/train.csv", help="Path to training CSV.")
    parser.add_argument("--val", default="split_sample/val.csv", help="Path to validation CSV.")
    parser.add_argument("--out", default="model.joblib", help="Output path for the saved model bundle.")
    args = parser.parse_args()

    print(f"Loading train from: {args.train}")
    train_raw = load_raw(args.train)
    print(f"Loading val   from: {args.val}")
    val_raw = load_raw(args.val)

    # Feature engineering. Clusters are FIT on train only, then re-used
    # (predict-only) on val, so val never leaks into the cluster geometry.
    train, kmeans_pickup, kmeans_dropoff = build_features(train_raw, fit_clusters=True, n_clusters=N_CLUSTERS)
    val, _, _ = build_features(val_raw, kmeans_pickup, kmeans_dropoff, fit_clusters=False)

    # Outlier filtering: TRAIN ONLY. Val is left exactly as delivered so
    # evaluation reflects real-world data, outliers included.
    train = filter_training_outliers(train)

    model = build_pipeline()
    model.fit(train[ALL_FEATURES], train["log_trip_duration"])

    print("\n=== Performance ===")
    train_metrics = evaluate(model, train, "train")
    val_metrics = evaluate(model, val, "val")

    bundle = {
        "model": model,
        "kmeans_pickup": kmeans_pickup,
        "kmeans_dropoff": kmeans_dropoff,
        "features": ALL_FEATURES,
        "n_clusters": N_CLUSTERS,
        "ridge_alpha": RIDGE_ALPHA,
    }
    joblib.dump(bundle, args.out)
    print(f"\nSaved model bundle to: {args.out}")

    return train_metrics, val_metrics


if __name__ == "__main__":
    main()
    sys.exit(0)
