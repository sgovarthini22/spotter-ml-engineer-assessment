
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

train = pd.read_csv(DATA / "train-test.csv")
validation = pd.read_csv(DATA / "validation.csv")

print("\n========== WEIGHT INVESTIGATION ==========")

print("Negative weights:", (train["weight"] < 0).sum())
print("Zero weights:", (train["weight"] == 0).sum())
print("Positive weights:", (train["weight"] > 0).sum())

print("\nNegative weight records:")
print(
    train.loc[train["weight"] < 0,
              ["load_id", "pickup", "delivery", "weight", "posted_rate"]]
    .head(20).to_string(index=False)
)

print("\n========== MISSING VALUES ==========")
print("TRAIN:")
print(train.isnull().sum())

print("\nVALIDATION:")
print(validation.isnull().sum())

print("\n========== TARGET OUTLIERS ==========")
print(train["posted_rate"].quantile(
    [0, 0.01, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
))

print("\n========== NUMERICAL OUTLIERS ==========")

for col in ["distance", "weight", "market_index",
            "quote_signal", "posted_rate"]:

    q1 = train[col].quantile(0.25)
    q3 = train[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = ((train[col] < lower) |
             (train[col] > upper)).sum()

    print(f"{col}: {count} potential outliers")

print("\n========== CATEGORICAL VALUES ==========")

for col in ["pickup", "delivery", "equipment"]:
    print(f"\n{col}:")
    print(train[col].value_counts().head(15))

print("\n========== DATE DISTRIBUTION ==========")

train["date"] = pd.to_datetime(train["date"], errors="coerce")

print(train["date"].min())
print(train["date"].max())
print(train["date"].dt.to_period("M").value_counts().sort_index())

print("\n========== TRAIN / VALIDATION COLUMNS ==========")

print("Training only:", set(train.columns) - set(validation.columns))
print("Validation only:", set(validation.columns) - set(train.columns))

print("\n========== VALIDATION ID CHECK ==========")

print("Validation rows:", len(validation))
print("Unique load IDs:", validation["load_id"].nunique())

print("\n========== ANALYSIS COMPLETE ==========")
