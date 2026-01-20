"""
feature_engineering.py

Feature engineering for the CrossFit athletes dataset.

Assumes:
    - `athletes_clean.csv` exists in the current directory.
      (This is the output of the cleaning step.)

Steps:
    1. Load cleaned data.
    2. Remove any accidental index columns.
    3. Create `total_lift` = deadlift + candj + snatch.
    4. Save full feature dataset as `athletes_features.csv`.
    5. Split into train and test sets (fixed split) and save
       as `train.csv` and `test.csv`.
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def main(test_size: float = 0.2, random_state: int = 42) -> None:
    # 1. Load cleaned dataset
    df = pd.read_csv("athletes_clean.csv")

    # 2. Drop any extra index-like columns (e.g., "Unnamed: 0")
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]

    # 3. Create new feature: total_lift
    #    (Sum of the three main lifts)
    df["total_lift"] = df["deadlift"] + df["candj"] + df["snatch"]

    
    df["strength_per_bodyweight"] = df["total_lift"] / df["weight"]

    # 4. Save full feature dataset
    df.to_csv("athletes_features.csv", index=False)

    # 5. Train/test split with fixed random_state for reproducibility
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)


if __name__ == "__main__":
    main()
