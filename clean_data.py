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

from typing import List

import numpy as np
import pandas as pd


PATH = 'C:/Users/kisiu/Desktop/Applied Data Science/UChicago/Courses/7_MLOps/Assignments/Assignment 1/athlete-versioning/'
RAW_PATH = PATH + "athletes_raw.csv"
CLEAN_PATH = PATH + "athletes_v2.csv"


# I re-wrote the cleaning code including section on 'columns not relevant columns' and others
def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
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
    
    # Ensure we have these columns before filtering
    df = df.dropna(subset=[col for col in required_subset if col in df.columns])

    # Columns not needed for modeling
    cols_to_drop = [
        "affiliate",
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
        "train",
    ]

    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    return df



def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    # Remove Outliers
    df = df[df["weight"] < 1500]
    df = df[df["gender"] != "--"]
    df = df[df["age"] >= 18]
    df = df[(df["height"] < 96) & (df["height"] > 48)]

    # Lifts bounds 
    df = df[(df['deadlift'] > 0) & (df['deadlift'] <= 1105)|((df['gender'] == 'Female') & (df['deadlift'] <= 636))]
    df = df[(df["candj"] > 0) & (df["candj"] <= 395)]
    df = df[(df["snatch"] > 0) & (df["snatch"] <= 496)]
    df = df[(df["backsq"] > 0) & (df["backsq"] <= 1069)]
    return df



def clean_survey(df: pd.DataFrame) -> pd.DataFrame:
    decline_dict = {"Decline to answer|": np.nan}
    df = df.replace(decline_dict)

    survey_cols = ["background", "experience", "schedule", "howlong", "eat"]
    survey_cols = [c for c in survey_cols if c in df.columns]
    df = df.dropna(subset=survey_cols)
    return df



def impute_numeric_with_median(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        if col == "athlete_id":
            continue
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
    return df


def main() -> None:
    df = pd.read_csv(RAW_PATH)

    df = drop_irrelevant_columns(df)
    df = remove_outliers(df)
    df = clean_survey(df)
    df = impute_numeric_with_median(df)

    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned v2 dataset to {CLEAN_PATH}")


if __name__ == "__main__":
    main()



