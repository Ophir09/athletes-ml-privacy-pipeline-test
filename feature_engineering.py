"""
feature_engineering.py

Creates final modeling dataset and reproducible train/test split.

Inputs:
    - athletes_clean.csv

Outputs:
    - athletes_features.csv
    - train.csv
    - test.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def main(test_size: float = 0.2, random_state: int = 42) -> None:
    df = pd.read_csv("athletes_clean.csv")

    # Drop accidental index columns
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]

    # Core engineered features
    df["total_lift"] = df["deadlift"] + df["candj"] + df["snatch"]
    df["strength_per_bodyweight"] = df["total_lift"] / df["weight"]

    # Optional: enforce numeric stability
    df = df[df["strength_per_bodyweight"] > 0]

    # Save full feature dataset
    df.to_csv("athletes_features.csv", index=False)

    # Single, authoritative split
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)


if __name__ == "__main__":
    main()
