
import sys
import pandas as pd
import numpy as np

from pathlib import Path
from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from feature_engineering import engineer_features

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

# Load training dataset
df = pd.read_csv(DATA / "train-test.csv")

df["date"] = pd.to_datetime(df["date"])

# Chronological split
train_df = df[df["date"] < "2025-09-01"].copy()
valid_df = df[df["date"] >= "2025-09-01"].copy()

print("Training rows:", len(train_df))
print("Validation rows:", len(valid_df))

target = "posted_rate"

feature_columns = [
    "pickup", "delivery",
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight",
    "market_index", "quote_signal",
    "year", "month", "day",
    "day_of_week", "is_weekend",
    "day_of_year",
    "weight_missing", "market_index_missing",
    "negative_weight_flag",
    "route", "route_distance",
    "latitude_difference",
    "longitude_difference",
    "distance_ratio"
]

categorical_features = [
    "pickup", "delivery", "equipment", "route"
]

def evaluate_model(weight_strategy):

    print(f"\n========== {weight_strategy.upper()} ==========")

    # Engineer features independently
    train_features = engineer_features(
        train_df,
        negative_weight=weight_strategy
    )

    valid_features = engineer_features(
        valid_df,
        negative_weight=weight_strategy
    )

    X_train = train_features[feature_columns]
    X_valid = valid_features[feature_columns]

    y_train = train_df[target]
    y_valid = valid_df[target]

    model = CatBoostRegressor(
        iterations=1200,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="MAE",
        random_seed=42,
        verbose=200,
        allow_writing_files=False,
        thread_count=-1
    )

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_valid, y_valid),
        early_stopping_rounds=100,
        verbose=200
    )

    predictions = model.predict(X_valid)

    mae = mean_absolute_error(y_valid, predictions)
    rmse = np.sqrt(mean_squared_error(y_valid, predictions))
    r2 = r2_score(y_valid, predictions)

    print("\nMODEL RESULTS")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))
    print("Best iteration:", model.best_iteration_)

    model.save_model(
        MODELS / f"catboost_{weight_strategy}.cbm"
    )

    return {
        "strategy": weight_strategy,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "model": model
    }


if __name__ == "__main__":

    results = []

    for strategy in ["missing", "absolute"]:
        results.append(evaluate_model(strategy))

    print("\n========== FINAL COMPARISON ==========")

    for result in results:
        print(
            result["strategy"],
            "| MAE:", round(result["MAE"], 4),
            "| RMSE:", round(result["RMSE"], 4),
            "| R2:", round(result["R2"], 4)
        )

    best = min(results, key=lambda x: x["MAE"])

    print("\nBest strategy:", best["strategy"])
    print("Best validation MAE:", round(best["MAE"], 4))
