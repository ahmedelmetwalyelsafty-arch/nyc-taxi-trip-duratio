"""
predict.py
----------
Loads a saved model bundle (from train_model.py) and scores it on a CSV file.

This is intentionally a thin script: all feature logic lives in features.py
so that predictions here are guaranteed to be built exactly the same way as
during training (same distance formulas, same fitted KMeans zone
boundaries, same feature list/order).

Usage:
    python predict.py --model model.joblib --data split_sample/val.csv
    python predict.py --model model.joblib --data split_sample/test.csv

If the CSV includes a `trip_duration` column, metrics (RMSE/MAE/R2, in both
log-space and seconds-space) are printed. If it does not (a true "unlabeled"
prediction file), predictions are written to an output CSV instead.
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from features import build_features


def load_raw(path):
    df = pd.read_csv(path)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    return df


def main():
    parser = argparse.ArgumentParser(description="Load a saved model and score it on a CSV file.")
    parser.add_argument("--model", default="model.joblib", help="Path to the saved model bundle.")
    parser.add_argument("--data", required=True, help="Path to the CSV file to evaluate / predict on.")
    parser.add_argument("--out", default="predictions.csv", help="Where to write predictions if no ground truth is present.")
    args = parser.parse_args()

    print(f"Loading model bundle from: {args.model}")
    bundle = joblib.load(args.model)
    model = bundle["model"]
    kmeans_pickup = bundle["kmeans_pickup"]
    kmeans_dropoff = bundle["kmeans_dropoff"]
    feature_list = bundle["features"]

    print(f"Loading data from: {args.data}")
    df_raw = load_raw(args.data)

    # Re-use the exact zone boundaries fitted during training; never refit.
    df, _, _ = build_features(df_raw, kmeans_pickup, kmeans_dropoff, fit_clusters=False)

    y_pred_log = model.predict(df[feature_list])
    y_pred_s = np.expm1(y_pred_log)
    df["predicted_trip_duration_s"] = y_pred_s

    if "trip_duration" in df.columns:
        y_true_log = np.log1p(df["trip_duration"].values)
        y_true_s = df["trip_duration"].values

        rmse_log = root_mean_squared_error(y_true_log, y_pred_log)
        r2_log = r2_score(y_true_log, y_pred_log)

        rmse_s = root_mean_squared_error(y_true_s, y_pred_s)
        mae_s = mean_absolute_error(y_true_s, y_pred_s)
        r2_s = r2_score(y_true_s, y_pred_s)

        print("\n=== Evaluation ===")
        print(f"log-space   RMSE={rmse_log:.4f}  R2={r2_log:.4f}")
        print(f"seconds     RMSE={rmse_s:8.2f}  MAE={mae_s:7.2f}  R2={r2_s:.4f}")
    else:
        out_cols = ["id", "predicted_trip_duration_s"] if "id" in df.columns else ["predicted_trip_duration_s"]
        df[out_cols].to_csv(args.out, index=False)
        print(f"\nNo ground truth column found. Wrote predictions to: {args.out}")


if __name__ == "__main__":
    main()
