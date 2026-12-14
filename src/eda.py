import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    files = {
        "train": DATA_DIR / "train-test.csv",
        "validation": DATA_DIR / "validation.csv",
        "december": DATA_DIR / "december-chart-inputs.csv",
        "template": DATA_DIR / "validation-predictions-template.csv",
    }

    data = {}
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} file: {path}")
        data[name] = pd.read_csv(path)
        print(f"{name:12s}: {data[name].shape}")

    train = data["train"]
    print("\n========== TRAINING COLUMNS ==========")
    print(train.columns.tolist())

    print("\n========== FIRST 5 ROWS ==========")
    print(train.head().to_string())

    print("\n========== DATA TYPES ==========")
    print(train.dtypes.to_string())

    print("\n========== MISSING VALUES ==========")
    missing = train.isna().sum().sort_values(ascending=False)
    print(missing.to_string())
    missing.to_csv(OUTPUT_DIR / "missing_values.csv", header=["missing_count"])

    print("\n========== DUPLICATES ==========")
    print("Duplicate rows:", train.duplicated().sum())

    print("\n========== NUMERICAL SUMMARY ==========")
    print(train.describe().T.to_string())
    train.describe(include="all").T.to_csv(OUTPUT_DIR / "dataset_summary.csv")

    if "posted_rate" in train.columns:
        print("\n========== TARGET: posted_rate ==========")
        print(train["posted_rate"].describe().to_string())
        print("Missing target values:", train["posted_rate"].isna().sum())
    else:
        print("\nWARNING: 'posted_rate' target column was not found.")

    print("\nEDA BASIC ANALYSIS COMPLETED.")

if __name__ == "__main__":
    main()
