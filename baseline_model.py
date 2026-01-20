"""
baseline_model.py

Baseline regression model to predict total_lift.
Handles missing values via an imputer inside a sklearn Pipeline.

Works for:
    - v1: raw-derived data (with missing values)
    - v2: cleaned/imputed data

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
    train_df = pd.read_csv(f"train_{version}.csv")
    test_df = pd.read_csv(f"test_{version}.csv")

    """Drop rows with missing target (cannot train with NaN y)"""
    train_df = train_df.dropna(subset=["total_lift"])
    test_df = test_df.dropna(subset=["total_lift"])

    feature_cols: List[str] = ["age", "weight", "height"]

    X_train = train_df[feature_cols]
    y_train = train_df["total_lift"]

    X_test = test_df[feature_cols]
    y_test = test_df["total_lift"]

    # Pipeline: imputation + model
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression()),
        ]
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
    }

    print(json.dumps(metrics, indent=2))

    with open(METRICS_PATH_TEMPLATE.format(version=version), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(MODEL_PATH_TEMPLATE.format(version=version), "wb") as f:
        pickle.dump(pipeline, f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], required=True)
    args = parser.parse_args()

    train_and_evaluate(args.version)


if __name__ == "__main__":
    main()
