"""
baseline_model.py

Baseline regression model using engineered features
and fixed train/test split.
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
MODEL_PATH = "baseline_model.pkl"
METRICS_PATH = "metrics.json"


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_cols = [
        "age",
        "weight",
        "height",
        "strength_per_bodyweight",
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["total_lift"]

    X_test = test_df[feature_cols]
    y_test = test_df["total_lift"]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "rmse": rmse,
        "r2": r2,
        "features": feature_cols,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    print(json.dumps(metrics, indent=2))

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)


if __name__ == "__main__":
    main()
