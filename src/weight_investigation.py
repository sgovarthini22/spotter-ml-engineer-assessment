
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

train = pd.read_csv(DATA / "train-test.csv")
valid = pd.read_csv(DATA / "validation.csv")

for name, df in [("TRAIN", train), ("VALIDATION", valid)]:

    print(f"\n========== {name} ==========")

    print("Negative weights:", (df["weight"] < 0).sum())
    print("Zero weights:", (df["weight"] == 0).sum())
    print("Missing weights:", df["weight"].isna().sum())

    print("\nWeight statistics:")
    print(df["weight"].describe())

    print("\nNegative weight samples:")
    print(
        df.loc[df["weight"] < 0,
               ["load_id", "weight", "distance"]]
        .head(10).to_string(index=False)
    )

print("\n========== NEGATIVE WEIGHT ANALYSIS ==========")

negative = train[train["weight"] < 0]

print("Negative records:", len(negative))
print("Absolute weight statistics:")
print(negative["weight"].abs().describe())

print("\nRate comparison:")

train["weight_group"] = np.where(
    train["weight"] < 0,
    "Negative",
    "Non-negative"
)

print(
    train.groupby("weight_group")["posted_rate"]
    .agg(["count", "mean", "median"])
)

print("\nInvestigation completed.")
