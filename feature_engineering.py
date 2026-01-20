"""
baseline_model.py

Baseline regression model to predict total_lift.
Handles missing values via an imputer inside a sklearn Pipeline.

Works for:
    - v1: train_v1.csv / test_v1.csv
    - v2: train_v2.csv / test_v2.csv

Usage:
    py -3.11 baseline_model.py --version v1
    py -3.11 baseline_model.py --version v2
"""

from __future__ import annotations

import argparse
import json
import pickle
from typing import List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

MODEL_PATH_TEMPLATE = "baseline_model_{version}.pkl"
METRICS_PATH_TEMPLATE = "metrics_{version}.json"


def train_and_evaluate(version: str) -> None:
    """Train and evaluate a baseline regression model."""
    train_df = pd.read_csv(f"train_{version}.csv")
    test_df = pd.read_csv(f"test_{version}.csv")

    # Drop rows with missing target (cannot train with NaN y)
    original_train_rows = len(train_df)
    original_test_rows = len(test_df)
    train_df = train_df.dropna(subset=["total_lift"])
    test_df = test_df.dropna(subset=["total_lift"])

    feature_cols: List[str] = ["age", "weight", "height"]

    X_train = train_df[feature_cols]
    y_train = train_df["total_lift"]

    X_test = test_df[feature_cols]
    y_test = test_df["total_lift"]

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression()),
        ],
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "version": version,
        "rmse": rmse,
        "r2": r2,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": feature_cols,
        "missing_value_strategy": "median_imputation",
        "dropped_train_rows_missing_y": int(
            original_train_rows - len(train_df),
        ),
        "dropped_test_rows_missing_y": int(
            original_test_rows - len(test_df),
        ),
    }

    print(json.dumps(metrics, indent=2))

    metrics_path = METRICS_PATH_TEMPLATE.format(version=version)
    model_path = MODEL_PATH_TEMPLATE.format(version=version)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)


def main() -> None:
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        required=True,
    )
    args = parser.parse_args()
    train_and_evaluate(args.version)


if __name__ == "__main__":
    main()
