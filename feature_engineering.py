"""
feature_engineering.py

Compute total_lift and create train/test splits
for both dataset versions v1 (raw) and v2 (cleaned).

Usage:
    py -3.11 feature_engineering.py --version v1
    py -3.11 feature_engineering.py --version v2
"""

from __future__ import annotations

import argparse
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset(version: str) -> Tuple[pd.DataFrame, str]:
    if version == "v1":
        path = "athletes_raw.csv"
    elif version == "v2":
        path = "athletes_v2.csv"
    else:
        raise ValueError("version must be 'v1' or 'v2'")

    df = pd.read_csv(path)
    return df, path


def add_total_lift(df: pd.DataFrame) -> pd.DataFrame:
    # Assume these columns exist in both versions
    df["total_lift"] = df["deadlift"] + df["candj"] + df["snatch"]
    return df


def split_and_save(df: pd.DataFrame, version: str) -> None:
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    train_path = f"train_{version}.csv"
    test_path = f"test_{version}.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved {train_path} and {test_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], required=True)
    args = parser.parse_args()

    df, _ = load_dataset(args.version)
    df = add_total_lift(df)

    # Optional: drop weird index columns if present
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]

    # Save full features if you want (versioned)
    features_path = f"athletes_features_{args.version}.csv"
    df.to_csv(features_path, index=False)
    print(f"Saved {features_path}")

    split_and_save(df, args.version)


if __name__ == "__main__":
    main()
