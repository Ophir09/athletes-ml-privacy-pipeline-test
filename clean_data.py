"""
clean_data.py

Create dataset v2 (cleaned + imputed) from athletes_raw.csv.

Steps:
    - Drop irrelevant columns
    - Remove outliers (based on domain/EDA)
    - Clean survey responses
    - Impute missing numeric values with median
    - Save as athletes_v2.csv
"""

from __future__ import annotations
from typing import Iterable, List
import numpy as np
import pandas as pd

RAW_PATH = "athletes_raw.csv"
CLEAN_PATH = "athletes_v2.csv"


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns not needed for modeling and enforce required subset."""
    required_subset: List[str] = [
        "region",
        "age",
        "weight",
        "height",
        "howlong",
        "gender",
        "eat",
        "train",
        "background",
        "experience",
        "schedule",
        'howlong',
        'deadlift',
        'candj',
        'snatch',
        'backsq',
    ]
    required_present: Iterable[str] = [
        col for col in required_subset if col in df.columns
    ]
    df = df.dropna(subset=required_present)
    cols_to_drop = ["affiliate",
                    "team",
                    "name",
                    "athlete_id",
                    "fran",
                    "helen",
                    "grace",
                    "filthy50",
                    "fgonebad",
                    "run400",
                    "run5k",
                    "pullups",
                    "train"]

    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove outliers"""
    df = df[df["weight"] < 1500]
    df = df[df["gender"] != "--"]
    df = df[df["age"] >= 18]
    df = df[(df["height"] < 96) & (df["height"] > 48)]

    df = df[
        (
            (df["deadlift"] > 0) & (df["deadlift"] <= 1105)
            | ((df["gender"] == "Female") & (df["deadlift"] <= 636))
        )
    ]

    df = df[(df["candj"] > 0) & (df["candj"] <= 395)]
    df = df[(df["snatch"] > 0) & (df["snatch"] <= 496)]
    df = df[(df["backsq"] > 0) & (df["backsq"] <= 1069)]
    return df


def clean_survey(df: pd.DataFrame) -> pd.DataFrame:
    """Clean survey-like categorical fields and drop unusable rows."""
    decline_dict = {"Decline to answer|": np.nan}
    df = df.replace(decline_dict)

    survey_cols = ["background",  "experience", "schedule", "howlong", "eat"]
    survey_cols = [c for c in survey_cols if c in df.columns]
    df = df.dropna(subset=survey_cols)
    return df


def impute_numeric_with_median(df: pd.DataFrame) -> pd.DataFrame:
    """Impute numeric columns with median, excluding athlete_id."""
    numeric_cols = df.select_dtypes(include=["number"]).columns
    exclude_cols = {"athlete_id"}

    for col in numeric_cols:
        if col in exclude_cols:
            continue
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    return df


def main() -> None:
    """Run the full cleaning pipeline and save dataset v2."""
    df = pd.read_csv(RAW_PATH)
    df = drop_irrelevant_columns(df)
    df = remove_outliers(df)
    df = clean_survey(df)
    df = impute_numeric_with_median(df)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned v2 dataset to {CLEAN_PATH}")


if __name__ == "__main__":
    main()
