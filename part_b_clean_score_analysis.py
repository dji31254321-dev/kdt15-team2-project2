from pathlib import Path

import pandas as pd

from project_utils import load_and_prepare


OUTPUT_DIR = Path(__file__).resolve().parent
df = load_and_prepare()

print("[PPT 6-10] Cleaned and merged dataset")
print(df.info())
print("\nHead")
print(df.head())
print("\nDescribe")
numeric_df = df.select_dtypes(include="number")
print(numeric_df.describe().T[["count", "mean", "min", "50%", "max"]])

core_cols = [
    "pl_name",
    "pl_rade",
    "pl_bmasse",
    "pl_eqt",
    "sy_dist",
    "pl_trandep",
    "pl_trandur",
    "dark_forest_risk_score",
]
print("\nMissing values in core columns")
print(df[core_cols].isna().sum())

top10 = df[
    [
        "pl_name",
        "hostname",
        "star_type",
        "pl_rade",
        "pl_bmasse",
        "pl_eqt",
        "distance_ly",
        "reply_years",
        "voyager_years",
        "pl_trandep",
        "dark_forest_risk_score",
    ]
].head(10)

print("\nDark Forest Risk TOP 10")
print(top10)

df.to_csv(OUTPUT_DIR / "clean_dark_forest_dataset.csv", index=False, encoding="utf-8-sig")
top10.to_csv(OUTPUT_DIR / "dark_forest_top10.csv", index=False, encoding="utf-8-sig")

print("\nSaved:")
print(OUTPUT_DIR / "clean_dark_forest_dataset.csv")
print(OUTPUT_DIR / "dark_forest_top10.csv")
